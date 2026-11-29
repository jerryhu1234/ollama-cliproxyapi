package chatcompletions

import (
	"encoding/json"
)

// repairChatToolPairing enforces the OpenAI-order contract that an assistant
// message with tool_calls is immediately followed by tool messages responding
// to every tool_call_id, and that role:"tool" messages only ever answer the
// assistant message right before them. Histories break this in practice when
// a session dies while a tool runs (a call whose output never arrives), when
// other items land between the call and its delayed output, or when an
// output's call_id matches nothing. The upstream rejects the whole request in
// those shapes ("Invalid request: an assistant message with 'tool_calls' must
// be followed by tool messages responding to each 'tool_call_id'"), so the
// converter repairs instead of passing them through, mirroring the host's
// repairClaudeToolPairing: missing results are synthesized as error notes,
// orphan or non-adjacent results fold into plain user text, and only answers
// adjacent to their assistant message keep role:"tool".
func repairChatToolPairing(messages []ccMessage) []ccMessage {
	if len(messages) == 0 {
		return messages
	}
	out := make([]ccMessage, 0, len(messages)+1)
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		if msg.Role != "assistant" || len(msg.ToolCalls) == 0 {
			if msg.Role == "tool" {
				// A tool response with no preceding unanswered call: fold the
				// text into a user message so it can ride along as ordinary
				// content instead of triggering the upstream pairing check.
				out = append(out, foldedToolResultMessage(msg))
				continue
			}
			out = append(out, msg)
			continue
		}
		pending := make(map[string]struct{}, len(msg.ToolCalls))
		for _, tc := range msg.ToolCalls {
			if tc.ID != "" {
				pending[tc.ID] = struct{}{}
			}
		}
		answered := make(map[string]struct{}, len(pending))
		out = append(out, msg)
		j := i + 1
		for j < len(messages) && messages[j].Role == "tool" {
			id := messages[j].ToolCallID
			if _, need := pending[id]; !need {
				break // not an answer to this assistant turn
			}
			if _, done := answered[id]; done {
				break // duplicate answer for the same call_id
			}
			answered[id] = struct{}{}
			out = append(out, messages[j])
			j++
		}
		// Every call the adjacent outputs did not cover gets a synthetic
		// result so the assistant turn is never left unanswered upstream.
		for _, tc := range msg.ToolCalls {
			if tc.ID == "" {
				continue
			}
			if _, done := answered[tc.ID]; done {
				continue
			}
			answered[tc.ID] = struct{}{}
			out = append(out, ccMessage{
				Role:       "tool",
				Content:    "Tool call was interrupted before any output was recorded.",
				ToolCallID: tc.ID,
			})
		}
		i = j - 1
	}
	return out
}

// foldedToolResultMessage demotes a stray role:"tool" message to a user
// message, preserving its content; when nothing visible remains the marker
// text keeps the user turn non-empty (same policy as the host repair).
func foldedToolResultMessage(msg ccMessage) ccMessage {
	content := msg.Content
	switch c := content.(type) {
	case nil:
		content = "Tool result was empty."
	case string:
		if c == "" {
			content = "Tool result was empty."
		}
	case []ccContentPart:
		if len(c) == 0 {
			content = "Tool result was empty."
		}
	}
	return ccMessage{Role: "user", Content: content}
}

const (
	rawSyntheticToolContent = "Tool call was interrupted before any output was recorded."
	rawEmptyToolContent     = "Tool result was empty."
)

// emptyHistoryPlaceholder is the synthesized user turn that keeps a
// translated body from carrying "messages": [], which the upstream rejects
// with its minItems validation ("Too small: expected array to have >=1
// items"). Histories arrive empty when the client sends nothing, when
// translation drops every message (e.g. a thinking-only assistant turn), or
// when a Chat Completions passthrough carries an empty array.
const emptyHistoryPlaceholder = "The conversation history is empty."

// repairRawChatToolPairing mirrors repairChatToolPairing on the generic
// message maps of a Chat Completions passthrough body, so a client-supplied
// history with orphan tool responses, empty tool_call_ids, or unanswered
// tool_calls is repaired before it reaches upstream. Healthy histories come
// back with changed=false — the caller keeps its byte-identical fast path.
// Messages that are not JSON objects are passed through as-is (they cannot
// express the pairing contract either way).
func repairRawChatToolPairing(raw json.RawMessage, has bool) ([]any, bool) {
	if !has || len(raw) == 0 {
		return nil, false
	}
	var messages []any
	if err := json.Unmarshal(raw, &messages); err != nil {
		return nil, false // not an array: leave the body to the upstream's own diagnostics
	}
	return repairOpenAIMessageMaps(messages)
}

// repairOpenAIMessageMaps applies the pairing policy to decoded message
// values, reusing repairChatToolPairing's shape: orphan and duplicate tool
// answers fold into user messages, every unanswered call_id gains a synthetic
// tool result, and the result is only reported as changed when something was
// actually moved.
func repairOpenAIMessageMaps(messages []any) ([]any, bool) {
	if len(messages) == 0 {
		// Upstream validates minItems >= 1 on messages; an empty history
		// (absent key left untouched — only an explicit empty/null array
		// reaches here) gains the placeholder user turn.
		return []any{map[string]any{"role": "user", "content": emptyHistoryPlaceholder}}, true
	}
	msgMap := func(v any) map[string]any { m, _ := v.(map[string]any); return m }
	out := make([]any, 0, len(messages)+1)
	changed := false
	fold := func(m map[string]any) any {
		changed = true
		folded := make(map[string]any, len(m)+1)
		for k, v := range m {
			folded[k] = v
		}
		folded["role"] = "user"
		delete(folded, "tool_call_id")
		content := folded["content"]
		switch c := content.(type) {
		case nil:
			folded["content"] = rawEmptyToolContent
		case string:
			if c == "" {
				folded["content"] = rawEmptyToolContent
			}
		case []any:
			if len(c) == 0 {
				folded["content"] = rawEmptyToolContent
			}
		}
		return folded
	}
	synthetic := func(id string) map[string]any {
		changed = true
		return map[string]any{
			"role":         "tool",
			"content":      rawSyntheticToolContent,
			"tool_call_id": id,
		}
	}
	for i := 0; i < len(messages); i++ {
		msg := msgMap(messages[i])
		if msg == nil {
			out = append(out, messages[i])
			continue
		}
		role, _ := msg["role"].(string)
		if role == "tool" {
			out = append(out, fold(msg))
			continue
		}
		if role != "assistant" {
			out = append(out, msg)
			continue
		}
		calls, _ := msg["tool_calls"].([]any)
		if len(calls) == 0 {
			out = append(out, msg)
			continue
		}
		pending := make(map[string]struct{}, len(calls))
		for _, c := range calls {
			cm, _ := c.(map[string]any)
			if cm == nil {
				continue
			}
			if id, _ := cm["id"].(string); id != "" {
				pending[id] = struct{}{}
			}
		}
		answered := make(map[string]struct{}, len(pending))
		out = append(out, msg)
		j := i + 1
		for j < len(messages) {
			next := msgMap(messages[j])
			if next == nil {
				break
			}
			nRole, _ := next["role"].(string)
			if nRole != "tool" {
				break
			}
			id, _ := next["tool_call_id"].(string)
			if _, need := pending[id]; !need {
				break // not an answer to this assistant turn
			}
			if _, done := answered[id]; done {
				out = append(out, fold(next))
				j++
				continue // duplicate answer folds into user text
			}
			answered[id] = struct{}{}
			out = append(out, next)
			j++
		}
		for id := range pending {
			if _, done := answered[id]; !done {
				out = append(out, synthetic(id))
				answered[id] = struct{}{}
			}
		}
		i = j - 1
	}
	if !changed {
		return messages, false
	}
	return out, true
}
