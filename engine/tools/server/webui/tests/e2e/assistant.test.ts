import { expect, test, type Page } from '@playwright/test';

const props = {
	model_alias: 'test-model',
	default_generation_settings: { n_ctx: 8192 },
	reasoning: { can_turn_off: true, efforts: ['low', 'high'], default_effort: 'low' }
};

async function server(page: Page) {
	const requests: Record<string, unknown>[] = [];
	await page.route('**/props', (route) => route.fulfill({ json: props }));
	await page.route('**/v1/chat/completions', (route) => {
		requests.push(route.request().postDataJSON());
		const content =
			'Answer **' + requests.length + '** ![hidden](https://invalid.example/image) <img src=x>';
		const delta = JSON.stringify({ choices: [{ delta: { content, reasoning_content: 'trace' } }] });
		return route.fulfill({
			contentType: 'text/event-stream',
			body: 'data: ' + delta + '\n\ndata: [DONE]\n\n'
		});
	});
	return requests;
}

test('only explicit tutorial text is submitted once, with the loaded model', async ({ page }) => {
	const requests = await server(page);
	await page.addInitScript(() =>
		localStorage.setItem(
			'LlamaCppWebui.config',
			JSON.stringify({
				custom: '{"temperature":12}',
				systemMessage: 'hidden prompt',
				temperature: 3
			})
		)
	);
	await page.goto('/?q=lesson%20one&model=other&temperature=1');
	await expect(page.locator('.markdown strong')).toHaveText('1');
	await expect(page.getByTitle('Regenerate')).toBeEnabled();
	await expect(page.locator('.markdown img')).toHaveCount(0);
	expect(requests).toHaveLength(1);
	expect(requests[0]).toEqual({
		model: props.model_alias,
		stream: true,
		return_progress: true,
		reasoning_format: 'auto',
		reasoning_effort: 'none',
		messages: [{ role: 'user', content: 'lesson one' }]
	});
	await expect(page).toHaveURL(/\/#\/chat\//);
	await page.reload();
	await expect(page.locator('.markdown strong')).toHaveText('1');
	await page.goto('/?new_chat=true#/');
	await expect(page.locator('h1')).toBeVisible();
	expect(requests).toHaveLength(1);
});

test('settings routes and old shortcuts do not expose tools or model management', async ({
	page
}) => {
	const requests = await server(page);
	const calls: string[] = [];
	page.on('request', (req) => {
		if (['fetch', 'xhr'].includes(req.resourceType())) calls.push(new URL(req.url()).pathname);
	});
	for (const path of ['settings/chat/general', 'settings/mcp', 'settings/import-export']) {
		await page.goto('/#/' + path);
		await expect(page).toHaveURL(/#\/$/);
		await page.keyboard.press('Control+,');
		await expect(page.locator('h1')).toBeVisible();
		await expect(page.locator('body')).not.toContainText(/MCP|Sampling|System prompt|llama\.cpp/i);
	}
	expect(calls.filter((path) => path !== '/props')).toEqual([]);
	expect(requests).toHaveLength(0);
});

test('versions, text files and history survive reload and deletion requires confirmation', async ({
	page
}) => {
	const requests = await server(page);
	await page.goto('/');
	await page.getByLabel('Thinking', { exact: true }).selectOption('high');
	await page
		.locator('input[type=file]')
		.setInputFiles({ name: 'note.txt', mimeType: 'text/plain', buffer: Buffer.from('sample') });
	await expect(page.locator('.composer .file')).toBeVisible();
	const composer = page.locator('.field textarea');
	await composer.fill('Test');
	await composer.press('Shift+Enter');
	await expect(composer).toHaveValue('Test\n');
	await composer.press('Enter');
	await expect(page.locator('.markdown strong')).toHaveText('1');
	expect(requests[0].reasoning_effort).toBe('high');
	expect(JSON.stringify(requests[0].messages)).toContain('sample');
	await page.getByTitle('Regenerate').click();
	await expect(page.locator('.markdown strong')).toHaveText('2');
	await page.getByTitle('Previous version').click();
	await expect(page.locator('.markdown strong')).toHaveText('1');
	await page.getByTitle('Edit', { exact: true }).click();
	await page.locator('.edit').fill('Revised');
	await page.getByText('Save and send').click();
	await expect(page.locator('.markdown strong')).toHaveText('3');
	await expect(page.getByTitle('Regenerate')).toBeEnabled();
	await page.reload();
	await expect(page.locator('.bubble')).toContainText('Revised');
	await page.getByTitle('All chats').click();
	await page.locator('.historyRow').getByTitle('Rename').click();
	await page.locator('dialog input').fill('Changed');
	await page.getByText('Save', { exact: true }).click();
	await page.getByPlaceholder('Search chats').fill('Changed');
	await expect(page.locator('.historyRow')).toHaveCount(1);
	await page.locator('.historyRow').getByTitle('Delete').click();
	await page.getByText('Cancel', { exact: true }).click();
	await expect(page.locator('.historyRow')).toHaveCount(1);
	await page.locator('.historyRow').getByTitle('Delete').click();
	await page.locator('dialog .danger').click();
	await expect(page.locator('.historyRow')).toHaveCount(0);
});

test('narrow screens, server recovery and unsupported reasoning', async ({ page }) => {
	await page.setViewportSize({ width: 360, height: 740 });
	await page.route('**/props', (route) => route.fulfill({ status: 503 }));
	await page.goto('/');
	await expect(page.getByRole('alert')).toBeVisible();
	await page.route('**/props', (route) => route.fulfill({ json: { ...props, reasoning: null } }));
	await page.getByText('Retry', { exact: true }).click();
	await expect(page.locator('.model')).toHaveText('test-model');
	await expect(page.locator('select')).toHaveCount(0);
	await page.getByTitle('Open sidebar').click();
	await page.locator('nav').getByTitle('All chats').click();
	await expect(page.locator('.library')).toBeVisible();
	expect(await page.locator('body').evaluate((el) => el.scrollWidth <= innerWidth)).toBe(true);
});

test('one active request serves queued chats in order without mixing histories', async ({
	page
}) => {
	const requests = await server(page);
	let release!: () => void;
	const pending = new Promise<void>((resolve) => (release = resolve));
	await page.route(
		'**/v1/chat/completions',
		async (route) => {
			await pending;
			await route.fallback();
		},
		{ times: 1 }
	);
	await page.goto('/');
	const composer = page.locator('.field textarea');
	await composer.fill('First');
	await page.getByTitle('Send message').click();
	await expect(page.getByTitle('Stop')).toBeVisible();
	await page.getByRole('navigation').getByTitle('New chat').click();
	await expect(page.locator('h1')).toBeVisible();
	await composer.fill('Second');
	await page.getByTitle('Send message').click();
	await expect(page.locator('.queue')).toContainText('Second');
	release();
	await expect(page.locator('.markdown strong')).toHaveText('2');
	expect(requests.map((request) => request.messages)).toEqual([
		[{ role: 'user', content: 'First' }],
		[{ role: 'user', content: 'Second' }]
	]);
	await page.getByTitle('First', { exact: true }).click();
	await expect(page.locator('.markdown strong')).toHaveText('1');
});

test('an authenticated server requires its key before sending', async ({ page }) => {
	const requests = await server(page);
	await page.route('**/props', (route) =>
		route.request().headers().authorization === 'Bearer test-key'
			? route.fulfill({ json: props })
			: route.fulfill({ status: 401 })
	);
	await page.goto('/');
	await page.getByPlaceholder('Server API key').fill('test-key');
	await expect(page.getByTitle('Send message')).toBeDisabled();
	await page.getByRole('button', { name: 'Connect', exact: true }).click();
	await expect(page.locator('.model')).toHaveText('test-model');
	expect(requests).toHaveLength(0);
});

// A fulfilled Playwright route closes its body immediately. Keep the first
// stream open after visible text so Stop and reload happen before [DONE].
async function holdFirstReply(page: Page) {
	await page.addInitScript(() => {
		const fetch = window.fetch.bind(window);
		window.fetch = async (url, init) => {
			const response = await fetch(url, init);
			if (!response.url.endsWith('/v1/chat/completions') || sessionStorage.getItem('held'))
				return response;
			sessionStorage.setItem('held', 'yes');
			const encoder = new TextEncoder();
			const stream = new ReadableStream({
				start(controller) {
					for (const content of ['Partial', ' reply']) {
						const data = JSON.stringify({ choices: [{ delta: { content } }] });
						controller.enqueue(encoder.encode('data: ' + data + '\n\n'));
					}
					init?.signal?.addEventListener('abort', () => controller.close(), { once: true });
				}
			});
			return new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } });
		};
	});
}

async function startPartial(page: Page) {
	await page.goto('/');
	await page.getByLabel('Thinking', { exact: true }).selectOption('high');
	await page.getByLabel('Message', { exact: true }).fill('First');
	await page.getByTitle('Send message').click();
	await expect(page.locator('article[aria-busy=true] .markdown')).toHaveText('Partial reply');
}

for (const stop of [false, true]) {
	test(
		'one reply survives ' + (stop ? 'Stop then reload' : 'reload during streaming'),
		async ({ page }) => {
			const requests = await server(page);
			await holdFirstReply(page);
			await startPartial(page);
			const resume = page.getByText('Continue', { exact: true });
			if (stop) {
				await page.getByTitle('Stop').click();
				await expect(resume).toBeEnabled();
			}
			await page.reload();
			await expect(page.locator('.markdown')).toHaveText('Partial reply');
			await expect(resume).toBeEnabled();
			expect(requests).toHaveLength(1);

			const thinking = page.getByLabel('Thinking', { exact: true });
			await thinking.selectOption('high');
			await resume.click();
			await expect(page.getByTitle('Regenerate')).toBeEnabled();
			expect(requests[1]).toMatchObject({
				reasoning_effort: 'none',
				messages: [
					{ role: 'user', content: 'First' },
					{ role: 'assistant', content: 'Partial reply' }
				]
			});
			expect(requests[1]).not.toHaveProperty('chat_template_kwargs');
			await expect(thinking).toHaveValue('high');
			await page.reload();
			await expect(page.locator('.markdown')).toContainText('Partial replyAnswer 2');
			await expect(page.locator('article')).toHaveCount(2);
			await expect(resume).toHaveCount(0);
			await expect(page.getByTitle('Previous version')).toHaveCount(0);
			expect(requests).toHaveLength(2);
		}
	);
}

test('always-thinking models recover by regenerating from the user message', async ({ page }) => {
	const requests = await server(page);
	await page.route('**/props', (route) =>
		route.fulfill({ json: { ...props, reasoning: { ...props.reasoning, can_turn_off: false } } })
	);
	await holdFirstReply(page);
	await startPartial(page);
	await page.getByTitle('Stop').click();
	await expect(page.getByTitle('Regenerate')).toBeEnabled();
	await expect(page.getByText('Continue', { exact: true })).toHaveCount(0);
	await page.getByTitle('Regenerate').click();
	await expect(page.locator('.markdown strong')).toHaveText('2');
	expect(requests[1]).toMatchObject({
		messages: [{ role: 'user', content: 'First' }],
		chat_template_kwargs: { reasoning_effort: 'high' }
	});
});

test('native low is distinct from Off on a model with Qwen4 efforts', async ({ page }) => {
	const requests = await server(page);
	await page.route('**/props', (route) =>
		route.fulfill({
			json: {
				...props,
				reasoning: { can_turn_off: true, efforts: ['xhigh', 'high', 'low'], default_effort: 'high' }
			}
		})
	);
	await page.goto('/');
	await page.getByLabel('Thinking', { exact: true }).selectOption('low');
	await page.getByLabel('Message', { exact: true }).fill('Test low');
	await page.getByTitle('Send message').click();
	await expect(page.getByTitle('Regenerate')).toBeEnabled();
	expect(requests[0]).toMatchObject({
		reasoning_effort: 'low',
		chat_template_kwargs: { reasoning_effort: 'low' }
	});
	await page.getByLabel('Thinking', { exact: true }).selectOption('none');
	await page.getByTitle('Regenerate').click();
	await expect(page.locator('.markdown strong')).toHaveText('2');
	expect(requests[1].reasoning_effort).toBe('none');
	expect(requests[1]).not.toHaveProperty('chat_template_kwargs');
});

test('a cancelled first queued turn can be reopened and sent after reload', async ({ page }) => {
	const requests = await server(page);
	await holdFirstReply(page);
	await startPartial(page);
	await page.getByRole('navigation').getByTitle('New chat').click();
	await expect(page.locator('h1')).toBeVisible();
	const input = page.getByLabel('Message', { exact: true });
	await input.fill('Cancel me');
	await page.getByTitle('Send message').click();
	await page.locator('.queue').getByTitle('Cancel').click();
	await expect(page.locator('.queue')).toHaveCount(0);
	await page.reload();
	await expect(page.getByTitle('Rename', { exact: true })).toBeVisible();
	await input.fill('Second');
	await page.getByTitle('Send message').click();
	await expect(page.locator('.markdown strong')).toHaveText('2');
	await expect(page.getByRole('alert')).toHaveCount(0);
	expect(requests[1].messages).toEqual([{ role: 'user', content: 'Second' }]);
});

test('a delayed tutorial prompt sends once without taking the live draft or its file', async ({
	page
}) => {
	const requests = await server(page);
	await page.route('**/props', (route) =>
		route.request().headers().authorization === 'Bearer test-key'
			? route.fulfill({ json: props })
			: route.fulfill({ status: 401 })
	);
	await page.goto('/?q=lesson');
	const key = page.getByPlaceholder('Server API key');
	await expect(key).toBeVisible();
	const input = page.getByLabel('Message', { exact: true });
	await input.fill('Separate draft');
	await page
		.locator('input[type=file]')
		.setInputFiles({
			name: 'draft.txt',
			mimeType: 'text/plain',
			buffer: Buffer.from('separate note')
		});
	await expect(page.locator('.file')).toContainText('draft.txt');
	await key.fill('test-key');
	await page.getByRole('button', { name: 'Connect', exact: true }).click();
	await expect(page.getByTitle('Regenerate')).toBeEnabled();
	expect(requests).toHaveLength(1);
	expect(requests[0].messages).toEqual([{ role: 'user', content: 'lesson' }]);
	await expect(input).toHaveValue('Separate draft');
	await expect(page.locator('.file')).toContainText('draft.txt');
	await page.getByTitle('Send message').click();
	await expect(page.locator('.markdown strong').last()).toHaveText('2');
	expect(JSON.stringify(requests[1].messages)).toContain('separate note');
	await page.reload();
	await expect(page.locator('.markdown strong').last()).toHaveText('2');
	expect(requests).toHaveLength(2);
});
