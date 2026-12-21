import type { DatabaseMessage, ChatMessageTimings, DatabaseMessageExtraTextFile } from '$lib/types';
import { MessageRole } from '$lib/enums';
import { DatabaseService as db } from '$lib/services/database.service';
import { ChatService } from '$lib/services/chat.service';
import { filterByLeafNodeId, getMessageDisplayList } from '$lib/utils/branching';
import { chatMessages, visible } from './model';

export type Draft = { text: string; files: DatabaseMessageExtraTextFile[] };
export const blank = (): Draft => ({ text: '', files: [] });

// A run owns its thread even when the reader navigates elsewhere. Persist
// a complete or interrupted reply once, not one IndexedDB write per token.
export class Thread {
	messages = $state.raw<DatabaseMessage[]>([]);
	leaf = $state('');
	draft = $state<Draft>(blank());
	error = $state('');
	answer = $state('');
	reasoning = $state('');
	controller = $state<AbortController>();
	// Show only the path being answered until its new leaf is committed.
	private streamingParent = $state('');
	rows = $derived(
		getMessageDisplayList(this.messages, this.streamingParent || this.leaf).filter((row) =>
			visible(row.message)
		)
	);
	last = $derived(this.rows.at(-1)?.message);

	constructor(readonly id: string) {}

	async load() {
		const [thread, messages] = await Promise.all([
			db.getConversation(this.id),
			db.getConversationMessages(this.id)
		]);
		if (!thread) return false;
		this.messages = messages;
		this.leaf = thread.currNode || '';
		return true;
	}

	async select(leaf: string) {
		if (this.controller) return;
		await db.updateCurrentNode(this.id, leaf);
		this.leaf = leaf;
		this.error = '';
	}

	async generate(
		model: string,
		effort: string,
		parent: string,
		input?: Draft,
		resume?: DatabaseMessage
	) {
		const controller = new AbortController();
		this.controller = controller;
		this.streamingParent = resume?.parent || parent;
		this.error = '';
		this.answer = resume?.content || '';
		this.reasoning = resume?.reasoningContent || '';
		let timings: ChatMessageTimings | undefined;
		let complete = false;
		try {
			if (input) {
				const message = await db.createMessageBranch(
					{
						convId: this.id,
						role: MessageRole.USER,
						type: 'text',
						content: input.text,
						extra: $state.snapshot(input.files),
						parent,
						timestamp: Date.now(),
						children: []
					},
					parent
				);
				parent = message.id;
				this.streamingParent = parent;
				await this.load();
			}
			const path = filterByLeafNodeId(this.messages, parent);
			try {
				await ChatService.sendMessage(
					chatMessages(path),
					{
						stream: true,
						model,
						custom:
							effort && effort !== 'on' ? JSON.stringify({ reasoning_effort: effort }) : undefined,
						onChunk: (chunk: string) => (this.answer += chunk),
						onReasoningChunk: (chunk: string) => (this.reasoning += chunk),
						onTimings: (data?: ChatMessageTimings) => {
							if (data) timings = data;
						},
						onComplete: () => {
							complete = true;
						}
					},
					this.id,
					controller.signal
				);
				if ((!complete || !this.answer.trim()) && !controller.signal.aborted)
					this.error = 'incomplete';
			} catch (error) {
				if (!controller.signal.aborted)
					this.error = error instanceof Error ? error.message : String(error);
			}
			if (this.answer.trim()) {
				const reply = {
					content: this.answer,
					reasoningContent: this.reasoning,
					timings,
					model,
					interrupted: !complete,
					timestamp: Date.now()
				};
				if (resume) await db.updateMessage(resume.id, reply);
				else
					await db.createMessageBranch(
						{
							...reply,
							convId: this.id,
							type: 'text',
							role: MessageRole.ASSISTANT,
							parent,
							children: []
						},
						parent
					);
				await this.load();
			} else if (controller.signal.aborted) {
				this.error = 'stopped';
			}
		} finally {
			this.controller = undefined;
			this.streamingParent = '';
			this.answer = '';
			this.reasoning = '';
		}
	}
}
