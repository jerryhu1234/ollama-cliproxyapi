package chatcompletions

import (
	"reflect"
	"strings"
	"testing"
)

// Every inbound leg must hand upstream a request whose tool-message pairing
// always satisfies the OpenAI-order contract, because the upstream gateway
// resolves the tool name of each role:"tool" message through the assistant
// tool_calls ("Invalid request: tool message needs a resolvable tool name")
// and rejects the whole request otherwise. The Responses leg is covered by
// tool_pairing_test.go; these tests pin the same policy on the Claude leg
// (claudeToChat translates tool_result blocks into role:"tool" messages) and
// the Chat Completions passthrough leg (buildOpenAIRequest hands the client
// history straight to upstream, so broken histories would leak through).

func claudeMsgRoles(t *testing.T, body string) []map[string]any {
	t.Helper()
	m := mustBuild(t, "claude", body, nil)
	rawMsgs, ok := m["messages"].([]any)
	if !ok {
		t.Fatalf("messages missing: %v", m)
	}
	out := make([]map[string]any, 0, len(rawMsgs))
	for _, raw := range rawMsgs {
		msg, ok := raw.(map[string]any)
		if !ok {
			t.Fatalf("message not an object: %v", raw)
		}
		out = append(out, msg)
	}
	return out
}

// A tool_result without tool_use_id must never become a role:"tool" message
// with an empty tool_call_id: the upstream cannot resolve its tool name and
// 400s the whole request. The repair folds it into a user message.
func TestBuildRequestClaudeToolResultWithoutID(t *testing.T) {
	body := `{"model":"claude-x","max_tokens":64,"messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"fs_read","input":{}}]},` +
		`{"role":"user","content":[{"type":"tool_result","content":"ok"}]}` +
		`]}`
	msgs := claudeMsgRoles(t, body)
	for i, msg := range msgs {
		if roleOf(msg) == "tool" {
			if id := toolCallIDOf(msg); id == "" {
				t.Fatalf("tool message with empty tool_call_id reached output at %d: %v", i, msg)
			}
		}
	}
	// The unanswered call keeps a synthesized result so the assistant turn is
	// never left unanswered, and the stray result text still rides along.
	roles := make([]string, 0, len(msgs))
	for _, m := range msgs {
		roles = append(roles, roleOf(m))
	}
	if !strings.Contains(strings.Join(roles, ","), "tool") {
		t.Fatalf("expected a (synthesized) tool result for t1, roles = %v", roles)
	}
	found := false
	for _, m := range msgs {
		if roleOf(m) == "tool" && toolCallIDOf(m) == "t1" {
			found = true
		}
	}
	if !found {
		t.Fatalf("synthesized result for t1 missing: %v", msgs)
	}
}

// An orphan tool_result (an id no assistant tool_use in the history answers)
// must fold into plain user text instead of reaching upstream as an
// unresolvable role:"tool" message.
func TestBuildRequestClaudeOrphanToolResult(t *testing.T) {
	body := `{"model":"claude-x","max_tokens":64,"messages":[` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"ghost","content":"orphan output"}]}` +
		`]}`
	msgs := claudeMsgRoles(t, body)
	for i, m := range msgs {
		if roleOf(m) == "tool" {
			t.Fatalf("orphan tool_result kept as tool message at %d: %v", i, m)
		}
	}
	last := msgs[len(msgs)-1]
	if roleOf(last) != "user" {
		t.Fatalf("folded result = %s, want user: %v", roleOf(last), last)
	}
	if content := last["content"]; content != "orphan output" {
		t.Fatalf("folded content = %v, want the result text", content)
	}
}

// A partially answered assistant turn (one of two tool_use blocks answered)
// keeps the real result and synthesizes the missing one, mirroring
// repairChatToolPairing.
func TestBuildRequestClaudeMissingResultSynthesized(t *testing.T) {
	body := `{"model":"claude-x","max_tokens":64,"messages":[` +
		`{"role":"assistant","content":[{"type":"tool_use","id":"a1","name":"f","input":{}},{"type":"tool_use","id":"a2","name":"g","input":{}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"a1","content":"ok"}]}` +
		`]}`
	msgs := claudeMsgRoles(t, body)
	ids := make([]string, 0, 2)
	for _, m := range msgs {
		if roleOf(m) == "tool" {
			ids = append(ids, toolCallIDOf(m))
		}
	}
	if !reflect.DeepEqual(ids, []string{"a1", "a2"}) {
		t.Fatalf("tool ids = %v, want [a1 a2] (real answer then synthesized)", ids)
	}
}

// The Chat Completions passthrough must repair a broken history before it
// reaches upstream: an orphan role:"tool" message folds into a user message,
// and unrelated fields survive untouched.
func TestBuildRequestOpenAIOrphanToolFolded(t *testing.T) {
	body := `{"model":"m","temperature":0.3,"messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"tool","tool_call_id":"zzz","content":"late output"}` +
		`]}`
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	m := decodeOut(t, out, eErr)
	rawMsgs, _ := m["messages"].([]any)
	if len(rawMsgs) != 2 {
		t.Fatalf("messages = %v", rawMsgs)
	}
	second := rawMsgs[1].(map[string]any)
	if roleOf(second) != "user" {
		t.Fatalf("orphan tool message kept as tool: %v", second)
	}
	if second["content"] != "late output" {
		t.Fatalf("folded content = %v, want late output", second["content"])
	}
	if m["temperature"] != float64(0.3) {
		t.Fatalf("temperature altered: %v", m["temperature"])
	}
}

// A missing tool answer in the passthrough history gets synthesized so the
// assistant turn is never left unanswered upstream.
func TestBuildRequestOpenAIMissingAnswerSynthesized(t *testing.T) {
	body := `{"model":"m","messages":[` +
		`{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"c1","content":"ok"}` +
		`]}`
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	m := decodeOut(t, out, eErr)
	rawMsgs, _ := m["messages"].([]any)
	if len(rawMsgs) != 3 {
		t.Fatalf("messages = %v", rawMsgs)
	}
	third := rawMsgs[2].(map[string]any)
	if roleOf(third) != "tool" || toolCallIDOf(third) != "c2" {
		t.Fatalf("synthesized result = %v, want tool c2", third)
	}
}

// A well-formed passthrough history stays byte-identical: the repair is a
// no-op detector on healthy input, preserving the raw-body fast path.
func TestBuildRequestOpenAIWellFormedPairingUnchanged(t *testing.T) {
	body := `{"model":"m","messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"c1","content":"ok"}` +
		`]}`
	out, eErr := BuildRequest("m", "openai", []byte(body), nil)
	if eErr != nil {
		t.Fatalf("unexpected error: %v", eErr)
	}
	if string(out) != body {
		t.Fatalf("well-formed history must pass through unchanged, got: %s", string(out))
	}
}
