import type {
	DatabaseMessage,
	DatabaseMessageExtra,
	ApiLlamaCppServerProps,
	ApiChatMessageData,
	DatabaseMessageExtraTextFile
} from '$lib/types';
import { AttachmentType, MessageRole } from '$lib/enums';
import { ChatService } from '$lib/services/chat.service';

export function thinkingOptions(info: ApiLlamaCppServerProps['reasoning']) {
	if (!info || !Array.isArray(info.efforts)) return [];
	const choices = [...info.efforts];
	if (info.default_effort === null) choices.unshift('on');
	if (info.can_turn_off) choices.unshift('none');
	return choices.length > 1 ? choices : [];
}

// The top-level field triggers the server's effort resolver. The template
// field preserves the exact advertised mode (client "low" can mean Off).
export function thinkingParams(effort: string) {
	if (!effort || effort === 'on') return undefined;
	return JSON.stringify({
		reasoning_effort: effort,
		chat_template_kwargs: effort === 'none' ? undefined : { reasoning_effort: effort }
	});
}

// Only text and explicitly attached text files belong in this client. Never replay
// hidden system prompts, tools, MCP payloads or reasoning from older conversations.
export function chatMessages(path: readonly DatabaseMessage[]): ApiChatMessageData[] {
	return path.filter(visible).map(({ role, content, extra }) => {
		const files = extra?.filter((file: DatabaseMessageExtra) => file.type === AttachmentType.TEXT);
		if (!files?.length) return { role, content };
		return ChatService.convertDbMessageToApiChatMessageData({
			role,
			content,
			extra: files
		} as DatabaseMessage);
	});
}

export function visible(message: DatabaseMessage) {
	return (
		message.role === MessageRole.USER ||
		(message.role === MessageRole.ASSISTANT && !!message.content)
	);
}

export function displayModel(name: string) {
	return (
		name
			.split(/[/\\]/)
			.pop()
			?.replace(/(?:-\d{5}-of-\d{5})?\.gguf$/i, '') || name
	);
}

// Match the desktop assistant's text attachment budget. Reject overlong content
// before sending so the user knows exactly what the model receives.
export const maxFiles = 5;
export const maxCharacters = 24000;
export const textExtensions = '.txt,.md,.csv,.json,.log,.py,.ts,.js,.cpp,.h,.yaml,.yml';
export async function readText(file: File): Promise<DatabaseMessageExtraTextFile> {
	if (
		!textExtensions.split(',').some((ext) => file.name.toLowerCase().endsWith(ext)) ||
		file.size > maxCharacters * 4
	)
		throw new Error(file.name);
	const content = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
	if (content.includes('\0') || content.length > maxCharacters) throw new Error(file.name);
	return { name: file.name, type: AttachmentType.TEXT, content };
}
