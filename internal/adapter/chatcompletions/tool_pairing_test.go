package chatcompletions

import (
	"strings"
	"testing"
)

// responsesToChat must hand upstream a request whose tool-call pairing always
// satisfies the OpenAI-order contract (an assistant message with tool_calls is
// followed by tool messages responding to every call_id), because the upstream
// rejects the whole request otherwise ("Invalid request: an assistant message
// with 'tool_calls' must be followed by tool messages responding to each
// 'tool_call_id'").

func responseInput(items string) string {
	return `{"model":"x","input":[` + items + `]}`
}

func msgRoles(t *testing.T, body string) []map[string]any {
	t.Helper()
	m := mustBuild(t, "openai-response", responseInput(body), nil)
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

func roleOf(m map[string]any) string {
	role, _ := m["role"].(string)
	return role
}

func toolCallIDOf(m map[string]any) string {
	id, _ := m["tool_call_id"].(string)
	return id
}

// A tool result that arrives later than its call (interleaved with other
// items) cannot stay a role:"tool" message, because the upstream rejects the
// whole request when tool responses are not adjacent to their assistant
// message ("Invalid request: an assistant message with 'tool_calls' must be
// followed by tool messages..."). Mirrors CPA's repairClaudeToolPairing: the
// missing result is synthesized as an error right after the call, and the
// delayed one folds into a plain user message.
func TestResponsesToolResultInterleavedIsRelocated(t *testing.T) {
	msgs := msgRoles(t, `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},`+
		`{"type":"message","role":"user","content":"middle"},`+
		`{"type":"function_call_output","call_id":"c1","output":"ok"}`)
	var order []string
	for _, m := range msgs {
		order = append(order, roleOf(m))
	}
	want := []string{"assistant", "tool", "user", "user"}
	if strings.Join(order, ",") != strings.Join(want, ",") {
		t.Fatalf("message roles = %v, want %v (CPA pairing repair)", order, want)
	}
	if got := toolCallIDOf(msgs[1]); got != "c1" {
		t.Fatalf("synthesized tool tool_call_id = %q, want c1", got)
	}
	if content, _ := msgs[3]["content"].(string); !strings.Contains(content, "ok") {
		t.Fatalf("folded delayed output must keep its text: %v", msgs[3])
	}
}

// A call with no output anywhere must get a synthetic no-result tool response
// instead of leaving the assistant message unanswered upstream.
func TestResponsesCallWithoutOutputGetsSyntheticResult(t *testing.T) {
	msgs := msgRoles(t, `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}`)
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want 2 (assistant + synthetic tool)", len(msgs))
	}
	if roleOf(msgs[1]) != "tool" || toolCallIDOf(msgs[1]) != "c1" {
		t.Fatalf("second message = %v, want synthetic tool for c1", msgs[1])
	}
}

// Partial coverage: present outputs stay in place right after the call; only
// the missing ones are synthesized.
func TestResponsesMultiCallPartialOutputs(t *testing.T) {
	msgs := msgRoles(t, `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},`+
		`{"type":"function_call","call_id":"c2","name":"f","arguments":"{}"},`+
		`{"type":"function_call_output","call_id":"c2","output":"ok"}`)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d, want 3 (calls merge into one assistant turn)", len(msgs))
	}
	if toolCallIDOf(msgs[1]) != "c2" || toolCallIDOf(msgs[2]) != "c1" {
		t.Fatalf("tool order = [%s %s], want [c2 c1]", toolCallIDOf(msgs[1]), toolCallIDOf(msgs[2]))
	}
}

// An output whose call_id matches nothing must degrade to a user message, not
// an orphan role:"tool" message that the upstream rejects.
func TestResponsesOrphanOutputBecomesUserMessage(t *testing.T) {
	msgs := msgRoles(t, `{"type":"function_call_output","call_id":"ghost","output":"late result"}`)
	if len(msgs) != 1 {
		t.Fatalf("messages = %d, want 1", len(msgs))
	}
	if roleOf(msgs[0]) != "user" {
		t.Fatalf("orphan output role = %q, want user", roleOf(msgs[0]))
	}
}

// A valid pair must pass through byte-for-byte unchanged in order.
func TestResponsesValidPairUnchanged(t *testing.T) {
	msgs := msgRoles(t, `{"type":"message","role":"user","content":"q"},`+
		`{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},`+
		`{"type":"function_call_output","call_id":"c1","output":"ok"}`)
	var order []string
	for _, m := range msgs {
		order = append(order, roleOf(m))
	}
	if strings.Join(order, ",") != "user,assistant,tool" {
		t.Fatalf("roles = %v, want [user assistant tool]", order)
	}
}
