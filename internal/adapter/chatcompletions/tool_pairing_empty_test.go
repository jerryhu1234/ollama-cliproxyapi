package chatcompletions

import (
	"encoding/json"
	"testing"
)

// The upstream gateway validates array fields with minItems >= 1 and rejects
// the whole request with 400 "Too small: expected array to have >=1 items"
// when the translated body carries "messages": []. Every inbound leg can
// produce that shape: an empty or contentless history, a history whose only
// messages are dropped by translation (thinking-only assistant turns), or a
// Chat Completions passthrough of a client-supplied empty array. Each leg
// must synthesize a placeholder user turn instead.

func assertPlaceholderUserTurn(t *testing.T, m map[string]any) {
	t.Helper()
	rawMsgs, ok := m["messages"].([]any)
	if !ok {
		t.Fatalf("messages missing: %v", m)
	}
	if len(rawMsgs) != 1 {
		t.Fatalf("want one placeholder message, got %d: %v", len(rawMsgs), rawMsgs)
	}
	only := rawMsgs[0].(map[string]any)
	if roleOf(only) != "user" || only["content"] != emptyHistoryPlaceholder {
		t.Fatalf("placeholder turn wrong: %v", only)
	}
}

func TestBuildRequestClaudeEmptyMessages(t *testing.T) {
	m := mustBuild(t, "claude", `{"model":"claude-x","max_tokens":64,"messages":[]}`, nil)
	assertPlaceholderUserTurn(t, m)
}

func TestBuildRequestClaudeAllMessagesDropped(t *testing.T) {
	// A thinking-only assistant turn has no Chat Completions representable
	// payload and is dropped by the FR-005 omission policy; when it is the
	// whole history the translation must not hand upstream an empty array.
	m := mustBuild(t, "claude",
		`{"model":"claude-x","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"}]}]}`, nil)
	assertPlaceholderUserTurn(t, m)
}

func TestBuildRequestClaudeEmptyContentUserDropped(t *testing.T) {
	// A user turn with an empty content array contributes no message.
	m := mustBuild(t, "claude",
		`{"model":"claude-x","max_tokens":64,"messages":[{"role":"user","content":[]}]}`, nil)
	assertPlaceholderUserTurn(t, m)
}

func TestBuildRequestResponsesEmptyInput(t *testing.T) {
	m := mustBuild(t, "openai-response", `{"model":"x","input":[]}`, nil)
	assertPlaceholderUserTurn(t, m)
}

func TestBuildRequestResponsesWhitespaceInput(t *testing.T) {
	// Whitespace-only input is real content (HasContent passes); it
	// translates to one user message, so the minItems guard must not fire.
	m := mustBuild(t, "openai-response", `{"model":"x","input":"   "}`, nil)
	rawMsgs, ok := m["messages"].([]any)
	if !ok || len(rawMsgs) != 1 {
		t.Fatalf("messages = %v", m["messages"])
	}
	only := rawMsgs[0].(map[string]any)
	if roleOf(only) != "user" || only["content"] != "   " {
		t.Fatalf("whitespace input mangled: %v", only)
	}
}

func TestBuildRequestOpenAIEmptyMessagesArray(t *testing.T) {
	out, eErr := BuildRequest("m", "openai", []byte(`{"model":"m","messages":[]}`), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	var m map[string]any
	if err := json.Unmarshal(out, &m); err != nil {
		t.Fatalf("output is not JSON: %v", err)
	}
	assertPlaceholderUserTurn(t, m)
	if m["model"] != "m" {
		t.Fatalf("model altered: %v", m["model"])
	}
}
