import { describe, expect, test } from "bun:test";

import { autoIndexHelp, destinationShort, isRemoteProvider, privacyNote, textDestination } from "./copy";
import { REMOTE_AUTO_LIMIT } from "./indexer";

/** A ready provider: the model id is what tells "no provider" apart. */
const REMOTE = { id: "api:text-embedding-3-small", remote: true };
const LOCAL = { id: "local:test/model.gguf", remote: false };
const NO_PROVIDER = { id: "" };

describe("provider copy", () => {
    test("a remote provider says the text goes to the endpoint in Local Engine", () => {
        expect(isRemoteProvider(REMOTE)).toBe(true);
        expect(textDestination(REMOTE)).toContain("sent to the endpoint configured in Local Engine");
        expect(destinationShort(REMOTE)).toContain("Sent to the endpoint configured in Local Engine");
        expect(privacyNote(REMOTE)).toContain("sent to the endpoint configured in Local Engine");
        expect(privacyNote(REMOTE)).not.toContain("never leaves");
    });

    test("a local provider says the text stays on this device", () => {
        expect(isRemoteProvider(LOCAL)).toBe(false);
        expect(textDestination(LOCAL)).toContain("stays on this device");
        expect(destinationShort(LOCAL)).toContain("Stays on this device");
        expect(privacyNote(LOCAL)).toContain("never leaves it");
        expect(privacyNote(LOCAL)).not.toContain("API endpoint");
    });

    test("an absent flag counts as local", () => {
        // The contract makes `remote` optional: the safe reading of a provider
        // that says nothing is that it keeps the text, not that it ships it.
        expect(isRemoteProvider({ id: "local:test/model.gguf" })).toBe(false);
        expect(isRemoteProvider(undefined)).toBe(false);
        expect(destinationShort({ id: "local:test/model.gguf" })).toBe("Stays on this device");
    });

    test("no provider promises neither destination", () => {
        // Nothing is embedded at all, so claiming either destination would lie.
        expect(textDestination(NO_PROVIDER)).toContain("No provider is ready");
        expect(destinationShort(NO_PROVIDER)).toBe("Nothing is embedded");
        expect(destinationShort(null)).toBe("Nothing is embedded");
        expect(privacyNote(NO_PROVIDER)).toContain("no chat text is sent anywhere");
        expect(privacyNote(NO_PROVIDER)).not.toContain("API endpoint");
    });

    test("the automatic-indexing help states the cap only for a remote provider", () => {
        expect(autoIndexHelp(REMOTE)).toContain(`${REMOTE_AUTO_LIMIT} messages`);
        expect(autoIndexHelp(REMOTE)).toContain("Index this chat");
        expect(autoIndexHelp(LOCAL)).not.toContain("Index this chat");
        expect(autoIndexHelp(LOCAL)).toContain("this device");
    });

    test("memory never claims to choose the source", () => {
        for (const model of [REMOTE, LOCAL, NO_PROVIDER]) {
            const text = `${textDestination(model)} ${destinationShort(model)} ${privacyNote(model)} ${autoIndexHelp(model)}`;

            expect(text).not.toContain("API provider");
            expect(text).not.toContain("Local provider");
        }
    });
});
