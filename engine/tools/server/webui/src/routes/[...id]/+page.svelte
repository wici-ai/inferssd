<script lang="ts">
	import { onMount, tick, untrack } from 'svelte';
	import { SvelteMap, SvelteURL } from 'svelte/reactivity';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { DatabaseService as db } from '$lib/services/database.service';
	import { getAuthHeaders } from '$lib/utils/api-headers';
	import { settingsStore } from '$lib/stores/settings.svelte';
	import { AttachmentType } from '$lib/enums';
	import {
		PanelLeft,
		SquarePen,
		MessagesSquare,
		Plus,
		Search,
		ChevronDown,
		ChevronRight,
		ChevronLeft,
		CircleCheck,
		Copy,
		Pencil,
		Trash2,
		RotateCw,
		ArrowDown,
		X,
		Monitor,
		Sun,
		Moon,
		MessageCircle,
		Check,
		Cpu,
		ArrowUp,
		Square,
		Brain,
		FileText,
		CircleAlert,
		Play,
		Gauge
	} from '@lucide/svelte';
	import {
		displayModel,
		thinkingOptions,
		readText,
		maxFiles,
		textExtensions
	} from '$lib/assistant/model';
	import { Thread, blank, type Draft } from '$lib/assistant/session.svelte';
	import Markdown from '$lib/assistant/Markdown.svelte';
	import brand from '$lib/assistant/brand.svg';
	import '$lib/assistant/assistant.css';
	import type { DatabaseMessage, DatabaseConversation, ApiLlamaCppServerProps } from '$lib/types';

	let theme = $state('system');
	let collapsed = $state(false);
	let mobileOpen = $state(false);
	let expanded = $state(true);
	let chats = $state.raw<DatabaseConversation[]>([]);
	let current = $state(new Thread(''));
	let active = $state<Thread>();
	let busy = $state(false);
	let loading = $state(true);
	let initialized = $state(false);
	let historyOpen = $derived(page.params.id === 'chats');
	let title = $derived(chats.find((c) => c.id === current.id)?.name);
	let search = $state('');
	let props = $state.raw<ApiLlamaCppServerProps>();
	let model = $state('');
	let status = $state<'loading' | 'auth' | 'offline' | 'ready'>('loading');
	let apiKey = $state('');
	let effort = $state('');
	let choices = $derived(thinkingOptions(props?.reasoning));
	// The server cannot prefill an assistant message while thinking. Models
	// that require thinking can still regenerate from the original prompt.
	let canContinue = $derived(!props?.reasoning || props.reasoning.can_turn_off);
	let notice = $state('');
	let copied = $state('');
	let scrollArea: HTMLElement = $state()!;
	let input: HTMLTextAreaElement = $state()!;
	let picker: HTMLInputElement = $state()!;
	let follow = $state(true);
	let dialog: HTMLDialogElement = $state()!;
	let action = $state<'delete' | 'rename'>('rename');
	let target = $state<DatabaseConversation>();
	let newTitle = $state('');
	let editing = $state('');
	let edited = $state('');
	const drafts = new SvelteMap<string, Draft>();
	let api = $state('');
	let handoff = '';
	let runId = 0;
	let connection: AbortController | undefined;
	let copiedTimer: ReturnType<typeof setTimeout>;
	let queued = $state<{ thread: Thread; draft: Draft; effort: string }[]>([]);
	let pending = $derived(queued.filter((item) => item.thread === current));
	let lastTiming = $derived(current.rows.findLast((row) => row.message.timings)?.message.timings);
	let used = $derived(
		(lastTiming?.cache_n || 0) + (lastTiming?.prompt_n || 0) + (lastTiming?.predicted_n || 0)
	);
	let limit = $derived(props?.default_generation_settings?.n_ctx || 0);
	let ready = $derived(status === 'ready' && !busy && !loading);
	const modelLabel = $derived(displayModel(model));

	onMount(() => {
		theme = localStorage.getItem('assistant.theme') || 'system';
		api = new URL('./v1', location.href).href;
		// Tutorial links intentionally submit once, always in a fresh thread.
		// A URL cannot set model, tools, API key, sampling or the system prompt.
		const url = new SvelteURL(location.href);
		handoff = url.searchParams.get('q')?.trim() || '';
		void connect();
		void refresh()
			.then(async () => {
				// The hash router is not mounted yet during the initial onMount.
				// Finish navigation before opening a thread or submitting its text.
				if (url.search) {
					if (handoff || url.searchParams.get('new_chat') === 'true') url.hash = '#/';
					url.search = '';
					await goto(url, { replaceState: true });
				}
				initialized = true;
			})
			.catch(storageError);
		return () => {
			connection?.abort();
			active?.controller?.abort();
			clearTimeout(copiedTimer);
		};
	});

	async function connect() {
		connection?.abort();
		const abort = new AbortController();
		connection = abort;
		status = 'loading';
		const timeout = setTimeout(() => abort.abort(), 15000);
		try {
			const response = await fetch('./props', { headers: getAuthHeaders(), signal: abort.signal });
			if (response.status === 401 || response.status === 403) {
				status = 'auth';
				return;
			}
			if (!response.ok) throw new Error();
			const info: ApiLlamaCppServerProps = await response.json();
			if (!info.model_alias && !info.model_path) throw new Error();
			props = info;
			model = info.model_alias || info.model_path.split(/[/\\]/).pop() || '';
			effort = info.reasoning?.can_turn_off ? 'none' : info.reasoning?.default_effort || 'on';
			status = 'ready';
		} catch {
			if (connection === abort) status = 'offline';
		} finally {
			clearTimeout(timeout);
		}
	}

	function storageError() {
		notice = 'Could not save or read chats. Check site storage permissions and free space.';
	}

	async function refresh() {
		chats = await db.getAllConversations();
	}

	$effect(() => {
		const path = page.params.id || '';
		if (initialized)
			untrack(() => {
				void navigate(path).catch(storageError);
			});
	});

	async function navigate(path: string) {
		const version = ++runId;
		mobileOpen = false;
		editing = '';
		notice = '';
		search = '';
		if (path === 'chats') return;
		const id = /^chat\/([\w-]+)$/.exec(path)?.[1] || '';
		if (path && !id) {
			await goto('#/', { replaceState: true });
			return;
		}
		if (current.id !== id) {
			loading = true;
			drafts.set(current.id, current.draft);
			const waiting = queued.find((q) => q.thread.id === id)?.thread;
			const next = active?.id === id ? active : waiting || new Thread(id);
			try {
				if (id && !waiting && next !== active && !(await next.load())) {
					if (version === runId) await goto('#/', { replaceState: true });
					return;
				}
				if (version !== runId) return;
				next.draft = drafts.get(id) || blank();
				drafts.delete(id);
				current = next;
			} finally {
				if (version === runId) loading = false;
			}
		}
		loading = false;
		follow = true;
		await tick();
		if (input) resize();
	}

	$effect(() => {
		if (ready && !current.id && !historyOpen && handoff) {
			const text = handoff;
			handoff = '';
			untrack(() => void send({ text, files: [] }));
		}
	});

	function openChat(id = '') {
		mobileOpen = false;
		if (!id) {
			drafts.delete('');
			if (!current.id) current.draft = blank();
		}
		void goto(id ? '#/chat/' + id : '#/').then(() => input?.focus());
	}

	function themeChange() {
		theme = theme === 'system' ? 'light' : theme === 'light' ? 'dark' : 'system';
		localStorage.setItem('assistant.theme', theme);
	}

	async function copy(text: string, id: string) {
		try {
			await navigator.clipboard.writeText(text);
			copied = id;
			clearTimeout(copiedTimer);
			copiedTimer = setTimeout(() => (copied = ''), 1600);
		} catch {
			notice = 'Clipboard unavailable. Select the text and copy it manually.';
		}
	}

	function manage(chat: DatabaseConversation, type: typeof action) {
		target = chat;
		action = type;
		newTitle = chat.name;
		dialog.showModal();
		void tick().then(() => dialog.querySelector('input')?.select());
	}

	async function confirm() {
		if (!target) return;
		try {
			if (action === 'delete') {
				if (target.id === active?.id || queued.some((x) => x.thread.id === target?.id)) return;
				await db.deleteConversation(target.id);
				drafts.delete(target.id);
				if (target.id === current.id) {
					current = new Thread('');
					if (!historyOpen) openChat();
				}
			} else if (newTitle.trim()) await db.updateConversation(target.id, { name: newTitle.trim() });
			dialog.close();
			await refresh();
		} catch {
			storageError();
		}
	}

	async function attach(files: FileList | null) {
		const selection = Array.from(files || []);
		picker.value = '';
		const draft = current.draft;
		if (!selection.length) return;
		notice = '';
		try {
			if (draft.files.length + selection.length > maxFiles) throw new Error();
			draft.files.push(...(await Promise.all(selection.map(readText))));
		} catch {
			notice = 'Choose up to 5 UTF-8 text files of at most 24,000 characters each.';
		}
	}

	function resize() {
		input.style.height = 'auto';
		input.style.height = input.scrollHeight + 'px';
	}

	async function send(lesson?: Draft) {
		if (!ready) return;
		const draft = lesson ?? $state.snapshot(current.draft);
		draft.text = draft.text.trim();
		if (!draft.text) return;
		notice = '';
		busy = true;
		try {
			if (!current.id) {
				const chat = await db.createConversation(Array.from(draft.text).slice(0, 60).join(''));
				const thread = new Thread(chat.id);
				thread.leaf = await db.createRootMessage(chat.id);
				await db.updateCurrentNode(chat.id, thread.leaf);
				// A delayed handoff must not consume text or files entered during connection.
				if (lesson) thread.draft = current.draft;
				current = thread;
				await refresh();
				await goto('#/chat/' + chat.id);
			}
			if (!lesson) current.draft = blank();
			if (active) queued.push({ thread: current, draft, effort });
			else void run(current, current.leaf, draft);
			await tick();
			if (input) {
				resize();
				input.focus();
			}
		} catch {
			if (!lesson) current.draft = draft;
			storageError();
		} finally {
			busy = false;
		}
	}

	async function run(
		thread: Thread,
		parent: string,
		draft?: Draft,
		resume?: DatabaseMessage,
		choice = effort
	) {
		if (active || status !== 'ready' || (resume && !canContinue)) return;
		follow = true;
		active = thread;
		editing = '';
		try {
			const requestEffort = resume && props?.reasoning?.can_turn_off ? 'none' : choice;
			await thread.generate(model, requestEffort, parent, draft, resume);
			await refresh();
		} catch {
			storageError();
		} finally {
			active = undefined;
		}
		const next = queued.shift();
		if (next)
			void run(next.thread, next.thread.leaf, $state.snapshot(next.draft), undefined, next.effort);
	}

	function retry(message: DatabaseMessage) {
		void run(current, message.role === 'user' ? message.id : message.parent!);
	}

	function latest() {
		if (scrollArea) scrollArea.scrollTop = scrollArea.scrollHeight;
		follow = true;
	}

	$effect(() => {
		if (!follow) return;
		// Track incoming chunks as well as changes to the saved conversation.
		void current.rows;
		void current.answer;
		void current.reasoning;
		void current.controller;
		void tick().then(() => {
			if (follow) latest();
		});
	});

	let filtered = $derived(
		chats.filter((c) => c.name.toLowerCase().includes(search.trim().toLowerCase()))
	);
	const label = 'Local Assistant';
	const newChat = 'New chat';
	const sendLabel = 'Send message';
	const stopLabel = 'Stop';
	const allChats = 'All chats';
	const rename = 'Rename';
	const remove = 'Delete';
	const cancel = 'Cancel';
	const retryLabel = 'Regenerate';
	let running = $derived(!!current.controller);
	let stop = $derived(running && !current.draft.text.trim());
	let themeLabel = $derived(
		'Appearance' + ' · ' + (theme === 'system' ? 'System' : theme === 'dark' ? 'Dark' : 'Light')
	);
	let statusLabel = $derived(
		status === 'ready'
			? 'Connected'
			: status === 'auth'
				? 'Key required'
				: status === 'offline'
					? 'Offline'
					: 'Connecting…'
	);
</script>

<svelte:head><title>InferSSD · {label}</title></svelte:head>
<svelte:window
	onkeydown={(event) => {
		if (event.key === 'Escape') {
			mobileOpen = false;
			editing = '';
		}
	}}
/>
<div class="shell" class:collapsed class:mobileOpen data-theme={theme}>
	{#if mobileOpen}<button
			class="scrim"
			aria-label="Close sidebar"
			onclick={() => (mobileOpen = false)}
		></button>{/if}
	<aside>
		<div class="brand">
			<img src={brand} alt="WiCi AI Infer" />
			<button
				class="icon"
				title="Toggle sidebar"
				onclick={() => {
					if (mobileOpen) mobileOpen = false;
					else collapsed = !collapsed;
				}}><PanelLeft size={18} /></button
			>
		</div>
		<nav>
			<button
				class="nav"
				class:chosen={!historyOpen}
				onclick={() => openChat(current.id)}
				title={label}><MessageCircle size={18} /><span>{label}</span></button
			>
			<button class="nav" onclick={() => openChat()} title={newChat}
				><SquarePen size={17} /><span>{newChat}</span></button
			>
			<button
				class="nav"
				class:chosen={historyOpen}
				onclick={() => goto('#/chats')}
				title={allChats}><MessagesSquare size={18} /><span>{allChats}</span></button
			>
			{#if chats.length}
				<div class="recent">
					<button class="caption" aria-expanded={expanded} onclick={() => (expanded = !expanded)}
						>Recent chats{#if expanded}<ChevronDown size={14} />{:else}<ChevronRight
								size={14}
							/>{/if}</button
					>
					{#if expanded}
						{#each chats.slice(0, 4) as chat (chat.id)}
							<div class="thread" class:selected={!historyOpen && current.id === chat.id}>
								<button title={chat.name} class="ellipsis" onclick={() => openChat(chat.id)}
									>{chat.name}</button
								>
								{#if chat.id === active?.id}<span class="dot pulse"></span>
								{:else if !queued.some((x) => x.thread.id === chat.id)}<button
										class="icon remove"
										title={remove}
										onclick={() => manage(chat, 'delete')}><X size={13} /></button
									>{/if}
							</div>
						{/each}
					{/if}
				</div>
			{/if}
		</nav>
		<div class="railFoot">
			<div class="engine">
				<span class="dot" class:connected={status === 'ready'}></span>
				<div><strong>InferSSD</strong><span>{statusLabel}</span></div>
				<button
					class="icon"
					title={copied === 'api' ? 'Copied' : 'Copy API address'}
					onclick={() => copy(api, 'api')}
					>{#if copied === 'api'}<Check size={15} />{:else}<Copy size={15} />{/if}</button
				>
			</div>
			<div class="utilities">
				<button title={themeLabel} onclick={themeChange}
					>{#if theme === 'system'}<Monitor />{:else if theme === 'light'}<Sun />{:else}<Moon
						/>{/if}<span>{themeLabel}</span></button
				>
			</div>
		</div>
	</aside>
	<main>
		<div class="mobile">
			<button class="icon" title="Open sidebar" onclick={() => (mobileOpen = true)}
				><PanelLeft /></button
			><img src={brand} alt="WiCi AI Infer" /><button
				class="icon"
				title={newChat}
				onclick={() => openChat()}><Plus /></button
			>
		</div>
		{#if historyOpen}
			<section class="library">
				<div class="libraryHead">
					<h1>{allChats}</h1>
					<span class="count">{chats.length}</span>
					<label
						><Search size={15} /><input
							type="search"
							bind:value={search}
							placeholder="Search chats"
						/></label
					>
					<button class="primary" onclick={() => openChat()}><Plus size={15} />{newChat}</button>
				</div>
				{#each filtered as chat (chat.id)}
					<div class="historyRow">
						<time
							>{new Date(chat.lastModified).toLocaleDateString(undefined, {
								month: 'short',
								day: 'numeric'
							})}</time
						>
						<button class="ellipsis" onclick={() => openChat(chat.id)}>{chat.name}</button>
						<button class="icon" title={rename} onclick={() => manage(chat, 'rename')}
							><Pencil /></button
						>
						<button
							class="icon"
							title={remove}
							disabled={chat.id === active?.id || queued.some((x) => x.thread.id === chat.id)}
							onclick={() => manage(chat, 'delete')}><Trash2 /></button
						>
					</div>
				{:else}<p class="muted">
						{search ? 'No matching chats' : 'Conversations appear here.'}
					</p>{/each}
			</section>
		{:else}
			{#if title}
				<header>
					<strong class="ellipsis">{title}</strong>
					<button
						class="icon"
						title={rename}
						onclick={() => manage(chats.find((c) => c.id === current.id)!, 'rename')}
						><Pencil size={14} /></button
					>
					<span class="badge"><Monitor size={13} />This PC</span>
				</header>
			{/if}
			{#if current.id}
				<section
					class="scroll"
					bind:this={scrollArea}
					onscroll={() =>
						(follow =
							scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 60)}
				>
					<div class="column messages">
						{#each current.rows as { message: m, siblingIds, currentIndex: i, totalSiblings: total } (m.id)}
							<article class:user={m.role === 'user'}>
								{#if editing === m.id}
									<textarea class="edit" bind:value={edited} aria-label="Edit message"></textarea>
									<div class="actions">
										<button onclick={() => (editing = '')}>{cancel}</button><button
											class="primary"
											disabled={!edited.trim() || !!active}
											onclick={() =>
												run(current, m.parent!, {
													text: edited.trim(),
													files:
														m.extra?.filter(
															(f: DatabaseMessageExtra) => f.type === AttachmentType.TEXT
														) || []
												})}>Save and send</button
										>
									</div>
								{:else}
									{#if m.role === 'user'}
										<div class="bubble">
											{#each (m.extra || []).filter((f: DatabaseMessageExtra) => f.type === AttachmentType.TEXT) as file (file)}<span
													class="file"><FileText size={15} />{file.name}</span
												>{/each}{m.content}
										</div>
									{:else}
										{#if m.reasoningContent}<details>
												<summary><Brain />Thinking</summary>{m.reasoningContent}
											</details>{/if}
										<Markdown text={m.content} />
									{/if}
									<div class="actions">
										{#if total > 1}
											<button
												class="icon"
												title="Previous version"
												disabled={i === 0 || running}
												onclick={() => current.select(siblingIds[i - 1])}><ChevronLeft /></button
											>{i + 1}/{total}<button
												class="icon"
												title="Next version"
												disabled={i === total - 1 || running}
												onclick={() => current.select(siblingIds[i + 1])}><ChevronRight /></button
											>
										{/if}
										<button class="icon" title="Copy" onclick={() => copy(m.content, m.id)}
											>{#if copied === m.id}<CircleCheck />{:else}<Copy />{/if}</button
										>
										{#if m.role === 'user'}
											<button
												class="icon"
												title="Edit"
												disabled={!!active || !ready}
												onclick={() => {
													editing = m.id;
													edited = m.content;
												}}><Pencil /></button
											>
											{#if m.id === current.last?.id && !running}<button
													disabled={!!active || !ready}
													onclick={() => retry(m)}><RotateCw />Retry</button
												>{/if}
										{:else}
											<button
												class="icon"
												title={retryLabel}
												disabled={!!active || !ready}
												onclick={() => retry(m)}><RotateCw /></button
											>
											{#if canContinue && m.interrupted && m.id === current.last?.id}<button
													disabled={!!active || !ready}
													onclick={() => run(current, m.id, undefined, m)}><Play />Continue</button
												>{/if}
											{#if m.timings?.predicted_ms && m.timings.predicted_n}<span class="speed"
													><Gauge />{(
														(1000 * m.timings.predicted_n) /
														m.timings.predicted_ms
													).toFixed(1)} tok/s</span
												>{/if}
										{/if}
									</div>
								{/if}
							</article>
						{/each}
						{#if running}
							<article aria-busy="true">
								{#if current.reasoning}<details>
										<summary><Brain />Thinking</summary>{current.reasoning}
									</details>{/if}
								{#if current.answer}<Markdown text={current.answer} />{:else}<span class="waiting"
										><span class="dot pulse"></span>{current.reasoning
											? 'Thinking…'
											: 'Generating…'}</span
									>{/if}
							</article>
						{/if}
					</div>
				</section>
			{/if}
			<div class="dock" class:empty={!current.id}>
				<div class="column">
					{#if !follow && current.id}<button
							class="latest icon"
							title="Scroll to latest message"
							onclick={latest}><ArrowDown /></button
						>{/if}
					{#if !current.id}
						<h1>How can I help you today?</h1>
						<p class="intro">The model runs on this computer. Chats are saved in this browser.</p>
					{/if}
					{#if status === 'auth'}
						<form
							class="banner"
							onsubmit={(event) => {
								event.preventDefault();
								settingsStore.updateConfig('apiKey', apiKey.trim());
								void connect();
							}}
						>
							<input
								type="password"
								required
								placeholder="Server API key"
								bind:value={apiKey}
							/><button class="primary">Connect</button>
						</form>
					{:else if status === 'offline'}
						<div class="banner" role="alert">
							<CircleAlert />Cannot reach the model. Check that the server is running.<button
								onclick={connect}><RotateCw />Retry</button
							>
						</div>
					{/if}
					{#if notice || current.error}
						<div class="banner" role="alert">
							{notice ||
								(current.error === 'incomplete'
									? 'Incomplete response. Please retry.'
									: current.error === 'stopped'
										? 'Generation stopped.'
										: current.error)}
							<button
								class="icon"
								title="Dismiss"
								onclick={() => {
									notice = '';
									current.error = '';
								}}><X /></button
							>
						</div>
					{/if}
					{#if active && active !== current}<div class="banner">
							<button onclick={() => openChat(active?.id)}
								>Another chat is running<ChevronRight /></button
							>
						</div>{/if}
					{#each pending as item (item)}<div class="queue">
							<span class="ellipsis">Queued · {item.draft.text}</span><button
								class="icon"
								title={cancel}
								onclick={() => (queued = queued.filter((q) => q !== item))}><X /></button
							>
						</div>{/each}
					<div class="composer">
						{#each current.draft.files as file, index (file)}<button
								class="file"
								onclick={() => current.draft.files.splice(index, 1)}
								><FileText />{file.name}<X /></button
							>{/each}
						<div class="field">
							<input
								hidden
								type="file"
								multiple
								accept={textExtensions}
								bind:this={picker}
								onchange={() => attach(picker.files)}
							/>
							<button class="icon" title="Attach text files" onclick={() => picker.click()}
								><Plus size={20} /></button
							>
							<textarea
								rows="1"
								aria-label="Message"
								placeholder="Ask your local model anything."
								bind:this={input}
								bind:value={current.draft.text}
								oninput={resize}
								onkeydown={(event) => {
									if (
										event.key === 'Enter' &&
										!event.shiftKey &&
										!event.isComposing &&
										event.keyCode !== 229
									) {
										event.preventDefault();
										void send();
									}
								}}
							></textarea>
						</div>
						<div class="controls">
							{#if choices.length}
								<label class="thinking" class:on={effort !== 'none'} title="Thinking">
									<Brain /><span
										>{effort === 'none' ? 'Off' : effort === 'on' ? 'Enabled' : effort}</span
									><ChevronDown size={13} />
									<select aria-label="Thinking" bind:value={effort}>
										{#each choices as choice (choice)}<option value={choice}
												>{choice === 'none' ? 'Off' : choice === 'on' ? 'Enabled' : choice}</option
											>{/each}
									</select>
								</label>
							{/if}
							<span class="model" title={model}
								><Cpu /><span class="ellipsis">{modelLabel || statusLabel}</span></span
							>
							{#if limit > 0}
								<span
									class="usage"
									title={'Last context usage' +
										' · ' +
										used.toLocaleString() +
										' / ' +
										limit.toLocaleString() +
										' tokens'}
									><span class="meter" style:--usage={Math.min(100, (100 * used) / limit) + '%'}
									></span>{#if used}{used.toLocaleString()}{/if}</span
								>
							{/if}
							<button
								class="send"
								disabled={!stop && (!ready || !current.draft.text.trim())}
								title={stop ? stopLabel : sendLabel}
								aria-label={stop ? stopLabel : sendLabel}
								onclick={() => (stop ? current.controller?.abort() : send())}
								>{#if stop}<Square size={12} fill="currentColor" />{:else}<ArrowUp
										size={18}
									/>{/if}</button
							>
						</div>
					</div>
				</div>
			</div>
		{/if}
	</main>
	<dialog bind:this={dialog}>
		<form
			onsubmit={(event) => {
				event.preventDefault();
				void confirm();
			}}
		>
			<h2>{action === 'rename' ? rename : 'Delete this chat?'}</h2>
			{#if action === 'rename'}<input required aria-label={rename} bind:value={newTitle} />{:else}<p
				>
					{target?.name}
				</p>{/if}
			<div>
				<button type="button" onclick={() => dialog.close()}>{cancel}</button><button
					class="primary"
					class:danger={action === 'delete'}
					disabled={action === 'rename' && !newTitle.trim()}
					>{action === 'rename' ? 'Save' : remove}</button
				>
			</div>
		</form>
	</dialog>
</div>
