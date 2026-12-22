<script lang="ts">
	import { remark } from 'remark';
	import gfm from 'remark-gfm';
	import breaks from 'remark-breaks';
	import toHtml from 'remark-rehype';
	import stringify from 'rehype-stringify';
	import { visit } from 'unist-util-visit';
	import type { Root } from 'mdast';

	let { text }: { text: string } = $props();

	// Model output is untrusted. Do not render HTML, fetch external images or
	// allow generated links to navigate to local application routes.
	const processor = remark()
		.use(gfm)
		.use(breaks)
		.use(() => (tree: Root) => {
			visit(tree, (node, index, parent) => {
				if (!parent || index === undefined) return;
				if (node.type === 'image' || node.type === 'imageReference') {
					parent.children[index] = { type: 'text', value: node.alt || '' };
				}
				if (
					(node.type === 'link' || node.type === 'definition') &&
					!/^https?:\/\//i.test(node.url)
				) {
					node.url = '';
				}
			});
		})
		.use(toHtml)
		.use(stringify);

	let html = $derived(String(processor.processSync(text)));
</script>

<div class="markdown">{@html html}</div>
