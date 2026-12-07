import type { PluginManifest } from "../types/smileychat-plugin-api";

export const embeddingsMemoryManifest: PluginManifest = {
    id: "smiley-embeddings-memory",
    name: "Smiley Embeddings Memory",
    version: "0.2.0",
    description:
        "Needs an embeddings provider (Smiley Local Engine is the official one). It indexes your chat messages and injects the most relevant old fragments into the prompt. It downloads nothing itself: the provider does. With a local provider your chat text never leaves your device; with an API provider it is sent to the endpoint configured there.",
    main: "dist/index.js",
    minAppVersion: "0.0.7",
    requires: [{ capability: "embeddings", version: 1, optional: false }],
    permissions: [
        "state:read",
        "actions",
        "chat:prompt-inject",
        "chat:message-update",
        "ui:settings",
        "ui:header",
        "ui:modals",
        "ui:styles",
        "storage",
    ],
    apiVersion: 1,
    category: "memory-lore",
};
