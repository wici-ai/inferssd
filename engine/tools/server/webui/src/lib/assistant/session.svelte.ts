import type { DatabaseMessage, ChatMessageTimings, DatabaseMessageExtraTextFile } from '$lib/types';
import { MessageRole } from '$lib/enums';
import { DatabaseService as db } from '$lib/services/database.service';
import { ChatService } from '$lib/services/chat.service';
import { filterByLeafNodeId, getMessageDisplayList } from '$lib/utils/branching';
import { chatMessages, thinkingParams, visible } from './model';

export type Draft = { text: string; files: DatabaseMessageExtraTextFile[] };
export const blank = (): Draft => ({ text: '', files: [] });

// A run owns its thread even when the reader navigates elsewhere.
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
		// Older cancelled queues can have a root but no saved selection.
		this.leaf =
			thread.currNode || messages.find((m: DatabaseMessage) => m.type === 'root')?.id || '';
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
			let replyId = resume?.id;
			let content = this.answer;
			let writing: Promise<void> | undefined;
			let writeError: unknown;

			// Publish only committed text. Reload can destroy the page without
			// running cleanup, so every checkpoint is a resumable reply.
			const save = async (interrupted: boolean) => {
				const reply = {
					content,
					reasoningContent: this.reasoning,
					timings,
					model,
					interrupted,
					timestamp: Date.now()
				};
				if (replyId) {
					await db.updateMessage(replyId, reply);
				} else {
					const message = await db.createMessageBranch(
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
					replyId = message.id;
				}
				this.answer = reply.content;
			};
			// Coalesce chunks received during a write. One writer owns the
			// branch ID and finalization waits for it before clearing the flag.
			const checkpoint = async () => {
				try {
					while (content !== this.answer) await save(true);
				} catch (error) {
					writeError = error;
					controller.abort();
				} finally {
					writing = undefined;
				}
			};
			try {
				await ChatService.sendMessage(
					chatMessages(path),
					{
						stream: true,
						model,
						custom: thinkingParams(effort),
						onChunk: (chunk: string) => {
							content += chunk;
							if (!writing && content.trim()) writing = checkpoint();
						},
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
				if ((!complete || !content.trim()) && !controller.signal.aborted) this.error = 'incomplete';
			} catch (error) {
				if (!controller.signal.aborted)
					this.error = error instanceof Error ? error.message : String(error);
			}
			await writing;
			if (writeError) throw writeError;
			if (replyId) {
				if (complete) await save(false);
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
