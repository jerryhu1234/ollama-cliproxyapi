// Package shared holds the wire helpers duplicated across the three
// protocol adapters: model-ID rewriting, tool-argument decoding, image
// source conversion, SSE framing, and redacted snippets.
package shared

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"ollama-cliproxyapi/internal/errclass"
)

// SSEFramer buffers SSE bytes across chunks and yields complete frames.
// Multiple data: lines within one frame join with "\n" per the SSE spec;
// comments, heartbeats, and stray blank lines are skipped; a frame is
// emitted only when at least one event:/data: line was seen. Raw blocks
// are captured verbatim (including line terminators) only when wantRaw is
// set — pass false when no consumer reads them.
type SSEFramer struct {
	buf       []byte          // partial line carried across Push calls
	eventType string          // current event: value
	data      strings.Builder // joined data: payloads of the current frame
	sawFrame  bool            // event:/data: seen since last emit
	wantRaw   bool
	raw       []byte // verbatim current block when wantRaw
}

// NewSSEFramer prepares a framer; wantRaw enables verbatim block capture.
func NewSSEFramer(wantRaw bool) *SSEFramer {
	return &SSEFramer{wantRaw: wantRaw}
}

// Push appends one network chunk to the framer buffer.
func (f *SSEFramer) Push(chunk []byte) {
	f.buf = append(f.buf, chunk...)
}

// Next returns the next complete frame (eventType, joined data, raw block).
// ok=false means the buffer needs more input.
func (f *SSEFramer) Next() (eventType, data string, raw []byte, ok bool) {
	for {
		i := bytes.IndexByte(f.buf, '\n')
		if i < 0 {
			return "", "", nil, false
		}
		line := f.buf[:i] // excludes \n, may include \r
		f.buf = f.buf[i+1:]
		if f.wantRaw {
			f.raw = append(f.raw, line...)
			f.raw = append(f.raw, '\n')
		}
		text := strings.TrimSuffix(string(line), "\r")
		switch {
		case text == "":
			if !f.sawFrame {
				continue // stray blank line between frames
			}
			eventType, data, raw = f.eventType, f.data.String(), f.raw
			f.eventType = ""
			f.data.Reset()
			f.sawFrame = false
			f.raw = nil
			return eventType, data, raw, true
		case strings.HasPrefix(text, ":"):
			// SSE comment/heartbeat: raw capture only.
		case strings.HasPrefix(text, "event:"):
			f.eventType = strings.TrimSpace(strings.TrimPrefix(text, "event:"))
			f.sawFrame = true
		case strings.HasPrefix(text, "data:"):
			if f.data.Len() > 0 {
				f.data.WriteByte('\n')
			}
			f.data.WriteString(strings.TrimPrefix(strings.TrimPrefix(text, "data:"), " "))
			f.sawFrame = true
		default:
			// Unknown lines are ignored outside raw capture.
		}
	}
}

// RewriteModelID rewrites the top-level model field of a native-format
// request body to the bare upstream ID.
//
// The rewrite is a byte splice (sjson), never a decode/remarshal: every byte
// outside the model value — field order, whitespace, nested numbers such as
// large integers a float64 roundtrip would mangle (FR-005 fidelity) — passes
// through exactly. A remarshal reordered the whole document alphabetically
// and copied it, which both allocated a second multi-MB buffer per long
// request and perturbed every byte of the prompt, plausibly defeating the
// upstream's prompt-prefix cache.
//
// The common bare-ID/prefix case is a pure no-op: a body whose top-level
// model already decodes to the upstream ID is returned untouched (same
// backing array). formatLabel names the source protocol in the
// malformed-JSON error.
//
// The old "model id cannot be represented as JSON" rejection is gone: it
// existed because the rewrite concatenated `"`+id+`"`, so a quote or backslash
// in a catalog id produced an invalid document. sjson JSON-encodes the value
// (quotes, backslashes, control characters and non-ASCII all round-trip), so
// every id is representable. The one remaining silent mutation is invalid
// UTF-8 — encoding a Go string with a bad byte yields U+FFFD — and that is
// rejected below, because sending a different model id than the catalog named
// is worse than failing.
func RewriteModelID(upstreamModel string, body []byte, formatLabel string) ([]byte, *errclass.Error) {
	if !utf8.ValidString(upstreamModel) {
		return nil, errclass.Translation("model id is not valid UTF-8")
	}
	// A literal JSON null body, an array/scalar, and a syntax error are all
	// malformed requests. Validation must precede the rewrite: sjson does not
	// validate its input and happily "rewrites" a corrupt document (and turns
	// a null body into {"model":...}), so the rejection cannot be recovered
	// afterwards.
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || trimmed[0] != '{' || !json.Valid(trimmed) {
		return nil, malformedRequestJSON(body, formatLabel)
	}
	// sjson rewrites the FIRST matching key while the upstream (last-wins,
	// like encoding/json) uses the LAST, so a body that repeats the top-level
	// model key would end up with a stale later value — or, worse, would look
	// like a no-op below while the upstream read the old id. That check must
	// precede the no-op comparison for the same reason. Duplicate keys are
	// pathological input, so they take the legacy decode path. The byte-count
	// is only a gate (it also matches nested "model" properties and quoted
	// mentions inside prompt text); the top-level scan decides, so a nested
	// schema property keeps the byte-preserving fast path. A duplicate whose
	// first occurrence is spelled with JSON escapes ("mo\u0064el") escapes
	// both gates: the fast path splices the escaped (gjson-resolved) key and
	// the request is routed to the client's UNrewritten model id — silently,
	// with no error. Risk accepted deliberately: no mainstream JSON encoder
	// emits escaped duplicate keys, detecting them needs an O(body) scan on
	// every request (or a loud rejection of a pathological input), and either
	// trade-off buys protection against input nothing produces.
	if bytes.Count(body, []byte(`"model"`)) > 1 && countTopLevelModelKeys(body) > 1 {
		return rewriteModelIDLastWins(upstreamModel, formatLabel, body)
	}
	if raw := gjson.GetBytes(body, "model"); raw.Type == gjson.String && raw.Str == upstreamModel {
		return body, nil
	}
	out, err := sjson.SetBytes(body, "model", upstreamModel)
	if err != nil {
		return nil, errclass.Translation("malformed " + formatLabel + " request JSON: " + err.Error())
	}
	return out, nil
}

// countTopLevelModelKeys counts the direct members of the top-level object
// named "model" (nested ones are not visited). It only runs for bodies that
// mention "model" more than once.
func countTopLevelModelKeys(body []byte) int {
	n := 0
	gjson.ParseBytes(body).ForEach(func(key, _ gjson.Result) bool {
		if key.Str == "model" {
			n++
		}
		return true
	})
	return n
}

// malformedRequestJSON renders the rejection for a body that is not a JSON
// object. It runs the pre-sjson decode only to reproduce encoding/json's own
// syntax-error text (callers and tests key off it), and to spell out the
// top-level-null case: a literal null unmarshals without error into a NIL
// map, and sjson would silently turn it into {"model":...} instead.
func malformedRequestJSON(body []byte, formatLabel string) *errclass.Error {
	var req map[string]json.RawMessage
	if err := json.Unmarshal(body, &req); err != nil {
		return errclass.Translation("malformed " + formatLabel + " request JSON: " + err.Error())
	}
	if req == nil {
		return errclass.Translation("malformed request body: JSON null is not a valid request")
	}
	// Unreachable for the gate above (a valid JSON object passes it), kept so
	// an unclassified body can never be forwarded as if it were rewritten.
	return errclass.Translation("malformed " + formatLabel + " request JSON: body is not a JSON object")
}

// rewriteModelIDLastWins is the legacy decode/remarshal kernel, retained only
// for bodies that repeat the top-level model key: encoding/json keeps the
// LAST occurrence, and remarshalling collapses the duplicates to one value.
// The model value is JSON-encoded rather than concatenated, so an id
// containing quotes/backslashes/control characters is escaped correctly here
// exactly as sjson escapes it on the fast path.
func rewriteModelIDLastWins(upstreamModel, formatLabel string, body []byte) ([]byte, *errclass.Error) {
	var req map[string]json.RawMessage
	if err := json.Unmarshal(body, &req); err != nil || req == nil {
		return nil, malformedRequestJSON(body, formatLabel)
	}
	quoted, err := json.Marshal(upstreamModel)
	if err != nil {
		return nil, errclass.Translation("malformed " + formatLabel + " request JSON: model id is not encodable")
	}
	req["model"] = json.RawMessage(quoted)
	out, err := json.Marshal(req)
	if err != nil {
		return nil, errclass.Translation("malformed " + formatLabel + " request JSON: " + err.Error())
	}
	return out, nil
}

// HasContent reports whether a raw content/instructions/arguments field is
// present (non-empty and not JSON null); it is the presence test used
// before string-or-parts decoding.
func HasContent(raw json.RawMessage) bool {
	return len(raw) > 0 && string(raw) != "null"
}

// DefaultArgs applies the FR-005/FR-006 absent-tool-arguments policy:
// whitespace-only or JSON-null arguments become an empty JSON object so
// every tool call carries valid arguments.
func DefaultArgs(args string) string {
	s := strings.TrimSpace(args)
	if s == "" || s == "null" {
		return "{}"
	}
	return args
}

// emptyObjectSchema is the normalized parameter schema for tools declared
// without one.
var emptyObjectSchema = json.RawMessage(`{"type":"object","properties":{}}`)

// ObjectSchema normalizes a tool parameter schema for Ollama's
// function-calling validator, which requires type:object.
//
// Absent or null schemas become the empty object schema. Object schemas that
// omit type (for example a top-level anyOf) get type:object injected. Schemas
// that already declare type, or that are not JSON objects, are returned
// untouched.
func ObjectSchema(raw json.RawMessage) json.RawMessage {
	if !HasContent(raw) {
		return emptyObjectSchema
	}
	return ensureObjectType(raw)
}

func ensureObjectType(raw json.RawMessage) json.RawMessage {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return raw
	}
	if _, ok := obj["type"]; ok {
		return raw
	}
	obj["type"] = json.RawMessage(`"object"`)
	out, err := json.Marshal(obj)
	if err != nil {
		return raw
	}
	return out
}

// ToolChoice kinds returned by DecodeToolChoice: "absent" (field missing
// or null), "auto", "any" (any/required), "none", "named" (forced single
// tool, name carries the tool name).
const (
	ToolChoiceAbsent = "absent"
	ToolChoiceAuto   = "auto"
	ToolChoiceAny    = "any"
	ToolChoiceNone   = "none"
	ToolChoiceNamed  = "named"
)

// AllToolChoiceKinds enumerates every ToolChoice* kind DecodeToolChoice
// returns, in kind order (absent/auto/any/none/named). Consumers'
// exhaustiveness tests must iterate this slice; add a kind here first.
var AllToolChoiceKinds = []string{
	ToolChoiceAbsent,
	ToolChoiceAuto,
	ToolChoiceAny,
	ToolChoiceNone,
	ToolChoiceNamed,
}

// DecodeToolChoice classifies a tool_choice value across the Chat
// Completions ({type:function,function:{name}}), Anthropic
// ({type:tool,name}), and Responses (string or {type:function,name})
// shapes into a normalized kind plus forced-tool name. Unknown types are
// a translation failure — tool_choice is never silently dropped (FR-005).
func DecodeToolChoice(raw json.RawMessage) (kind, name string, eErr *errclass.Error) {
	kind, name, namespace, eErr := DecodeToolChoiceIdentity(raw)
	if eErr == nil && namespace != "" && name != "" {
		name = namespace + "__" + name
	}
	return kind, name, eErr
}

// DecodeToolChoiceIdentity is the namespace-aware sibling of DecodeToolChoice.
// Existing consumers keep receiving a deterministic namespace-qualified name;
// newer consumers can retain the split Responses identity.
func DecodeToolChoiceIdentity(raw json.RawMessage) (kind, name, namespace string, eErr *errclass.Error) {
	if !HasContent(raw) {
		return ToolChoiceAbsent, "", "", nil
	}
	var tc struct {
		Type      string `json:"type"`
		Name      string `json:"name"`
		Namespace string `json:"namespace"`
		Function  struct {
			Name      string `json:"name"`
			Namespace string `json:"namespace"`
		} `json:"function"`
		Custom struct {
			Name      string `json:"name"`
			Namespace string `json:"namespace"`
		} `json:"custom"`
	}
	if err := json.Unmarshal(raw, &tc); err != nil {
		if s := strings.TrimSpace(string(raw)); s == `"auto"` || s == `"any"` ||
			s == `"required"` || s == `"none"` {
			switch strings.Trim(s, `"`) {
			case "auto":
				return ToolChoiceAuto, "", "", nil
			case "any", "required":
				return ToolChoiceAny, "", "", nil
			default:
				return ToolChoiceNone, "", "", nil
			}
		}
		return "", "", "", errclass.Translation("malformed tool_choice: " + err.Error())
	}
	name = tc.Function.Name
	namespace = tc.Function.Namespace
	if name == "" {
		name, namespace = tc.Custom.Name, tc.Custom.Namespace
	}
	if name == "" {
		name = tc.Name
	}
	if namespace == "" {
		namespace = tc.Namespace
	}
	switch tc.Type {
	case "auto":
		return ToolChoiceAuto, "", "", nil
	case "any", "required":
		return ToolChoiceAny, "", "", nil
	case "none":
		return ToolChoiceNone, "", "", nil
	case "tool", "function", "custom":
		if name == "" {
			return "", "", "", errclass.Translation("malformed tool_choice: named tool requires a name")
		}
		return ToolChoiceNamed, name, namespace, nil
	}
	return "", "", "", errclass.Translation(fmt.Sprintf("unsupported tool_choice type %q", tc.Type))
}

// DecodeArgs parses tool-call arguments JSON; empty arguments decode to an
// empty object so every tool call carries valid input (FR-005/FR-006:
// tool calls are never silently dropped).
//
// Accepted ceiling: cross-format legs round-trip args through float64;
// integers > 2^53 lose precision — Responses passthrough preserves bytes.
// Upgrade path: carry json.RawMessage end-to-end.
func DecodeArgs(args string) (any, *errclass.Error) {
	args = DefaultArgs(args)
	var v any
	if err := json.Unmarshal([]byte(args), &v); err != nil {
		return nil, errclass.Translation("malformed tool call arguments JSON: " + err.Error())
	}
	return v, nil
}

// ImageSource converts an image URL into the Anthropic image block
// source. Only data URLs whose media suffix ends in ";base64" decode to
// base64 sources; every other URL — including percent-encoded or plain
// data URLs — passes through verbatim as a url source so the encoding
// stays faithful and an upstream that cannot render it errors descriptively.
func ImageSource(url string) (map[string]any, *errclass.Error) {
	if rest, ok := strings.CutPrefix(url, "data:"); ok {
		comma := strings.Index(rest, ",")
		if comma < 0 {
			return nil, errclass.Translation("malformed data URL: missing ',' separator")
		}
		if strings.HasSuffix(rest[:comma], ";base64") {
			media := strings.TrimSuffix(rest[:comma], ";base64")
			if media == "" {
				media = "application/octet-stream"
			}
			return map[string]any{
				"type": "image",
				"source": map[string]any{
					"type": "base64", "media_type": media, "data": rest[comma+1:],
				},
			}, nil
		}
	}
	return map[string]any{
		"type":   "image",
		"source": map[string]any{"type": "url", "url": url},
	}, nil
}

// ClaudeStopToFinish maps Anthropic Messages stop reasons to Chat
// Completions finish reasons (FR-006). One table serves the messages
// adapter's streaming and non-stream paths so they cannot diverge:
// refusal maps to content_filter, and unmapped reasons fall back to stop
// by the FR-006 best-effort policy. The pair with FinishToClaudeStop is
// a symmetric round-trip (refusal ↔ content_filter).
func ClaudeStopToFinish(stop string) string {
	switch stop {
	case "tool_use":
		return "tool_calls"
	case "max_tokens":
		return "length"
	case "refusal":
		return "content_filter"
	default: // end_turn, stop_sequence, unknown
		return "stop"
	}
}

// FinishToClaudeStop is the inverse of ClaudeStopToFinish: Chat
// Completions finish reasons to Messages stop reasons, served from this
// one shared table so the chatcompletions adapter's streaming and
// non-stream paths match it exactly. content_filter maps to refusal so a
// mapped reason round-trips; unmapped reasons fall back to end_turn by
// the FR-006 best-effort policy.
func FinishToClaudeStop(finish string) string {
	switch finish {
	case "tool_calls":
		return "tool_use"
	case "length":
		return "max_tokens"
	case "content_filter":
		return "refusal"
	default: // stop, stop_sequence, unknown
		return "end_turn"
	}
}

// TerminalReason resolves a converted result's terminal stop/finish
// reason when two signals exist (FR-006): observed tool calls outrank the
// status-derived reason, so a terminal "incomplete" cannot downgrade
// tool_calls to length. toolReason/statusReason carry the target
// protocol's vocabulary ("tool_calls"/"length" for Chat Completions,
// "tool_use"/"max_tokens" for Messages). Responses-target STATUS fields
// are exempt — status derives positionally (truncation→incomplete) because
// tool calls are represented by output items, not status vocabulary;
// applies to CC finish_reason and Claude stop_reason vocabularies only.
func TerminalReason(toolCallsSeen bool, toolReason, statusReason string) string {
	if toolCallsSeen {
		return toolReason
	}
	return statusReason
}

// ResponseStatusFromCCFinish maps a Chat Completions finish_reason into
// the Responses status vocabulary (FR-006): only "length" is truncation
// and maps to incomplete; every other reason — including unknown or
// absent values — completes the response. Shared by the non-streaming
// converter and the stream terminal so the mapping cannot diverge across
// the sibling routes (FR-005/FR-006 consistency).
func ResponseStatusFromCCFinish(finish string) string {
	if finish == "length" {
		return "incomplete"
	}
	return "completed"
}

// ResponseStatusFromClaudeStop maps a Messages stop_reason into the
// Responses status vocabulary (FR-006): only "max_tokens" is truncation
// and maps to incomplete; every other reason — including unknown or
// absent values — completes the response. Shared by the non-streaming
// converter and the stream message_stop handler so the mapping cannot
// diverge across the sibling routes (FR-005/FR-006 consistency).
func ResponseStatusFromClaudeStop(stop string) string {
	if stop == "max_tokens" {
		return "incomplete"
	}
	return "completed"
}

// CCFinishFromResponseStatus maps a Responses result status back to the
// Chat Completions finish_reason vocabulary (inverse of
// ResponseStatusFromCCFinish) so synthesized non-Responses output cannot
// drift from the forward mapping.
func CCFinishFromResponseStatus(status string) string {
	if status == "incomplete" {
		return "length"
	}
	return "stop"
}

// ClaudeStopFromResponseStatus maps a Responses result status back to the
// Anthropic stop_reason vocabulary (inverse of
// ResponseStatusFromClaudeStop) so synthesized non-Responses output cannot
// drift from the forward mapping.
func ClaudeStopFromResponseStatus(status string) string {
	if status == "incomplete" {
		return "max_tokens"
	}
	return "end_turn"
}

// ClaudeMaxTokens applies the FR-005 max_tokens policy shared by every
// Claude-source converter: a positive value passes through, and an
// absent, zero, or negative value defaults to 4096 instead of failing
// translation or silently dropping the cap. One kernel serves all legs
// so identical Anthropic requests cannot diverge between rejecting,
// unbounding, and defaulting depending on the routed model.
func ClaudeMaxTokens(maxTokens int64) int64 {
	if maxTokens > 0 {
		return maxTokens
	}
	return 4096
}

// ClaudeSystemText renders the Anthropic Messages top-level system field
// (JSON string or text-block array) as instruction text (FR-005). Text
// blocks join with blank lines; non-text blocks are rejected descriptively
// rather than dropped. One kernel serves every adapter translating a
// Claude system field so separator and rejection policy cannot diverge.
func ClaudeSystemText(raw json.RawMessage) (string, *errclass.Error) {
	if !HasContent(raw) {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", errclass.Translation("malformed system field")
	}
	var b strings.Builder
	for _, blk := range blocks {
		if blk.Type != "text" {
			return "", errclass.Translation(fmt.Sprintf("unsupported system block type %q", blk.Type))
		}
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		b.WriteString(blk.Text)
	}
	return b.String(), nil
}

// ToolResultImageNote is the leading text part of the user-level carrier
// that receives images relocated out of tool results: tool fields in the
// Chat Completions protocol carry text only, so adapters move the image
// into the nearest user turn the model can see, marked with this note.
const ToolResultImageNote = "[image from a tool result: tool-result fields carry text only]"

// FunctionCallOutputContent flattens a Responses function_call_output.output
// field: the text the tool-result field carries, plus any image parts
// separated out for relocation (tool fields carrying images natively —
// Anthropic tool_result — keep them in place; text-only fields get them
// moved into a user message by the adapter). Text parts are input_text,
// output_text, or text; image parts are input_image or image_url. Any other
// part type is rejected rather than dropped: dropping turns content into
// silence (FR-005).
func FunctionCallOutputContent(raw json.RawMessage) (string, []ContentPart, *errclass.Error) {
	if !HasContent(raw) {
		return "", nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil, nil
	}
	var parts []struct {
		Type     string          `json:"type"`
		Text     string          `json:"text"`
		ImageURL json.RawMessage `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, errclass.Translation("function_call_output.output must be a string or an array of text parts: " + err.Error())
	}
	var b strings.Builder
	var images []ContentPart
	for _, p := range parts {
		switch p.Type {
		case "text", "input_text", "output_text":
			b.WriteString(p.Text)
		case "image_url", "input_image":
			url, eErr := OpenAIImageURL(p.ImageURL)
			if eErr != nil {
				return "", nil, eErr
			}
			images = append(images, ContentPart{ImageURL: url})
		default:
			return "", nil, errclass.Translation(fmt.Sprintf(
				"unsupported tool content part type %q; tool results carry text and images only", p.Type))
		}
	}
	return b.String(), images, nil
}

// ToolResultContent flattens a Claude tool_result content field: the text
// the tool-result field carries, plus any image blocks separated out for
// relocation (see ToolResultImageNote and FunctionCallOutputContent for
// the relocation policy). Text blocks are type "text"; image blocks carry
// an Anthropic image source (url or base64). Any other block type is
// rejected descriptively rather than dropped (FR-005); targetNoun names
// the target wire vocabulary so each serving route keeps its own wording.
// One kernel serves all adapters so the flatten and rejection policy
// cannot diverge again.
func ToolResultContent(raw json.RawMessage, targetNoun string) (string, []ContentPart, *errclass.Error) {
	if !HasContent(raw) {
		return "", nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil, nil
	}
	var blocks []struct {
		Type   string `json:"type"`
		Text   string `json:"text"`
		Source struct {
			Type      string `json:"type"`
			URL       string `json:"url"`
			MediaType string `json:"media_type"`
			Data      string `json:"data"`
		} `json:"source"`
	}
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", nil, errclass.Translation("tool_result content must be a string or an array of blocks")
	}
	var b strings.Builder
	var images []ContentPart
	for _, blk := range blocks {
		switch blk.Type {
		case "text":
			b.WriteString(blk.Text)
		case "image":
			url, eErr := ClaudeImageURL(blk.Source.Type, blk.Source.URL, blk.Source.MediaType, blk.Source.Data)
			if eErr != nil {
				return "", nil, eErr
			}
			images = append(images, ContentPart{ImageURL: url})
		default:
			return "", nil, errclass.Translation(fmt.Sprintf(
				"unsupported tool_result block type %q; %s", blk.Type, targetNoun))
		}
	}
	return b.String(), images, nil
}

// ClaudeImageURL converts an Anthropic image block source into an image
// URL for OpenAI-style targets, encoding base64 sources as data URLs
// (FR-005 multimodal preservation). Strict validation shared by every
// call site: url sources need a url, base64 sources need data, and
// unknown source types are named descriptively — never a silently
// corrupt data: URL.
func ClaudeImageURL(srcType, url, mediaType, data string) (string, *errclass.Error) {
	switch srcType {
	case "url":
		if url == "" {
			return "", errclass.Translation("image source missing url")
		}
		return url, nil
	case "base64":
		if data == "" {
			return "", errclass.Translation("base64 image source missing data")
		}
		if mediaType == "" {
			mediaType = "application/octet-stream"
		}
		return "data:" + mediaType + ";base64," + data, nil
	default:
		return "", errclass.Translation(fmt.Sprintf("unsupported image source type %q", srcType))
	}
}

// SSEEvent renders one named SSE frame.
func SSEEvent(name string, v any) []byte {
	b, _ := json.Marshal(v) // composed marshallable types only; cannot fail
	out := make([]byte, 0, len("event: ")+len(name)+len("\ndata: ")+len(b)+2)
	out = append(out, "event: "...)
	out = append(out, name...)
	out = append(out, "\ndata: "...)
	out = append(out, b...)
	return append(out, '\n', '\n')
}

// IsSSEDone reports whether a framer-stripped SSE data payload is the
// terminal [DONE] sentinel; surrounding whitespace and CR are ignored.
func IsSSEDone(payload string) bool {
	return strings.TrimSpace(payload) == "[DONE]"
}

// ---- Chat Completions reasoning (thinking) normalization ----

// ReasoningDetail is one entry of a Chat Completions "reasoning_details"
// array — the vendor-specific structured form of thinking text.
type ReasoningDetail struct {
	Text string `json:"text"`
}

// ReasoningFields decodes the spellings upstreams use for Chat Completions
// thinking text, embedded untagged so one decode serves the streaming delta
// and the non-streaming message. Vendors such as ollama return
// "reasoning" (string) plus "reasoning_details" (array of {text,...}) and
// never the standard "reasoning_content" that the host's OpenAI-to-Claude
// translator and most OpenAI clients read.
type ReasoningFields struct {
	Reasoning        string            `json:"reasoning"`
	ReasoningContent string            `json:"reasoning_content"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details"`
}

// ReasoningText returns the thinking text carried by one message/delta and
// whether any is present. Priority: reasoning_details[].text (the
// authoritative per-token text; vendors mirror the plain string in it when
// both are present, so details-only avoids duplicating content), then
// "reasoning", then an already-standard "reasoning_content".
func (f *ReasoningFields) ReasoningText() (string, bool) {
	var parts []string
	for _, d := range f.ReasoningDetails {
		if strings.TrimSpace(d.Text) != "" {
			parts = append(parts, d.Text)
		}
	}
	if len(parts) > 0 {
		return strings.Join(parts, ""), true
	}
	if strings.TrimSpace(f.Reasoning) != "" {
		return f.Reasoning, true
	}
	if strings.TrimSpace(f.ReasoningContent) != "" {
		return f.ReasoningContent, true
	}
	return "", false
}

// BackfillReasoningContent copies vendor reasoning text onto the standard
// "reasoning_content" member of choices[].<field> (field is "delta" for
// streaming chunks, "message" for a full response) so consumers that only
// read the standard spelling still receive thinking text. It is the
// pass-through sibling of the adapters' own reasoning rendering, and the
// fix the ollama provider plugin applies to its own responses.
//
// nil means "unchanged": bodies without any reasoning field, members that
// already carry non-empty reasoning_content, non-array choices, and invalid
// JSON are all reported as unchanged so callers forward the original bytes.
func BackfillReasoningContent(body []byte, field string) []byte {
	if len(body) == 0 || !bytes.Contains(body, []byte("reasoning")) {
		return nil
	}
	if !gjson.ValidBytes(body) {
		return nil
	}
	choices := gjson.GetBytes(body, "choices")
	if !choices.IsArray() {
		return nil
	}
	out := body
	changed := false
	idx := -1
	choices.ForEach(func(_, choice gjson.Result) bool {
		idx++
		msg := choice.Get(field)
		if !msg.Exists() || !msg.IsObject() {
			return true
		}
		var fields ReasoningFields
		if err := json.Unmarshal([]byte(msg.Raw), &fields); err != nil {
			return true
		}
		text, ok := fields.ReasoningText()
		if !ok || strings.TrimSpace(fields.ReasoningContent) != "" {
			return true
		}
		updated, err := sjson.SetBytes(out, "choices."+strconv.Itoa(idx)+"."+field+".reasoning_content", text)
		if err != nil {
			return true
		}
		out = updated
		changed = true
		return true
	})
	if !changed {
		return nil
	}
	return out
}

// RespReasoningPart is one summary part of a Responses reasoning item.
type RespReasoningPart struct {
	Type string `json:"type"` // always "summary_text"
	Text string `json:"text"`
}

// RespReasoningItem is the reasoning output item shape shared by the
// non-stream result and the stream terminal payload: encrypted_content is
// always present (host parity) and summary carries the observed
// summary_text part.
type RespReasoningItem struct {
	ID               string              `json:"id"`
	Type             string              `json:"type"` // always "reasoning"
	EncryptedContent string              `json:"encrypted_content"`
	Summary          []RespReasoningPart `json:"summary"`
}

// NewRespReasoningItem renders one reasoning output item carrying text as
// its single summary_text summary part.
func NewRespReasoningItem(id, text string) RespReasoningItem {
	return RespReasoningItem{
		ID:      id,
		Type:    "reasoning",
		Summary: []RespReasoningPart{{Type: "summary_text", Text: text}},
	}
}

// ReasoningItemInProgress renders the reasoning item announcement: the same
// identity and type as the terminal item, status in_progress, and no summary
// content yet (the part-added event follows).
func ReasoningItemInProgress(id string) map[string]any {
	return map[string]any{"id": id, "type": "reasoning", "status": "in_progress", "summary": []any{}}
}

// ReasoningItemID derives a reasoning item identity from the response
// identity and choice index (host convention: rs_<response>_<choice>).
func ReasoningItemID(responseID string, choice int) string {
	return "rs_" + responseID + "_" + strconv.Itoa(choice)
}

// ClaudeThinkingBlock renders one Anthropic extended-thinking block. The
// signature member is intentionally omitted: vendor streams carry none, and
// historical thinking blocks are dropped by the claude->Chat Completions
// request policy, so nothing downstream validates it.
func ClaudeThinkingBlock(text string) map[string]any {
	return map[string]any{"type": "thinking", "thinking": text}
}

// ChatChunkBuilder synthesizes chat.completion.chunk frames with one
// shared shape so every openai-target stream synthesizer renders
// identical envelopes (FR-006): role chunks carry role plus empty
// content, an empty finish renders null, and usage is attached only when
// provided. A zero Created defaults to render-time now.
type ChatChunkBuilder struct {
	ID      string
	Model   string
	Created int64
}

// RoleChunk renders the leading assistant-role chunk.
func (b ChatChunkBuilder) RoleChunk() []byte {
	return b.frame(map[string]any{"role": "assistant", "content": ""}, nil, nil)
}

// Delta renders an intermediate delta chunk (null finish_reason).
func (b ChatChunkBuilder) Delta(delta any) []byte {
	return b.frame(delta, nil, nil)
}

// Finish renders the terminal chunk; an empty finish renders null.
func (b ChatChunkBuilder) Finish(finish string, usage map[string]any) []byte {
	var fr any
	if finish != "" {
		fr = finish
	}
	return b.frame(map[string]any{}, fr, usage)
}

func (b ChatChunkBuilder) frame(delta, finish any, usage map[string]any) []byte {
	created := b.Created
	if created == 0 {
		created = time.Now().Unix()
	}
	frame := map[string]any{
		"id":      b.ID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   b.Model,
		"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}},
	}
	if usage != nil {
		frame["usage"] = usage
	}
	raw, _ := json.Marshal(frame)
	return raw
}

// ClaudeEventEmitter renders canonical Anthropic Messages SSE frames so
// every claude-target stream synthesizer emits byte-identical shapes
// regardless of serving route (FR-006): every frame carries a named
// event: line, message_start usage always includes output_tokens:0
// beside input_tokens, and message_delta omits stop_sequence entirely
// (a null member breaks event-line-dispatching clients). Native
// Anthropic frames carry no created/timestamp value, so none is stored.
type ClaudeEventEmitter struct {
	id    string
	model string
}

// NewClaudeEventEmitter binds the emitter to the stream identity.
func NewClaudeEventEmitter(id, model string) ClaudeEventEmitter {
	return ClaudeEventEmitter{id: id, model: model}
}

// MessageStart opens the stream with an empty content list.
func (e ClaudeEventEmitter) MessageStart(inputTokens int64) []byte {
	return SSEEvent("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": e.id, "type": "message", "role": "assistant",
			"model": e.model, "content": []any{},
			"usage": map[string]any{"input_tokens": inputTokens, "output_tokens": 0},
		},
	})
}

// ContentBlockStart announces one content block; extra carries the
// block-type-specific fields (text, or id/name/input for tool_use).
func (e ClaudeEventEmitter) ContentBlockStart(index int, blockType string, extra map[string]any) []byte {
	block := make(map[string]any, len(extra)+1)
	block["type"] = blockType
	for k, v := range extra {
		block[k] = v
	}
	return SSEEvent("content_block_start", map[string]any{
		"type": "content_block_start", "index": index, "content_block": block,
	})
}

// ContentBlockDelta streams one partial delta (text_delta or
// input_json_delta).
func (e ClaudeEventEmitter) ContentBlockDelta(index int, delta map[string]any) []byte {
	return SSEEvent("content_block_delta", map[string]any{
		"type": "content_block_delta", "index": index, "delta": delta,
	})
}

// ContentBlockStop closes one content block.
func (e ClaudeEventEmitter) ContentBlockStop(index int) []byte {
	return SSEEvent("content_block_stop", map[string]any{
		"type": "content_block_stop", "index": index,
	})
}

// MessageDelta renders the terminal delta; a nil stopReason omits
// stop_reason, and stop_sequence is never emitted. A nil usage map omits
// usage; both serving routes always attach it.
func (e ClaudeEventEmitter) MessageDelta(stopReason *string, usage map[string]any) []byte {
	delta := map[string]any{}
	if stopReason != nil {
		delta["stop_reason"] = *stopReason
	}
	payload := map[string]any{"type": "message_delta", "delta": delta}
	if usage != nil {
		payload["usage"] = usage
	}
	return SSEEvent("message_delta", payload)
}

// MessageStop terminates the stream.
func (e ClaudeEventEmitter) MessageStop() []byte {
	return SSEEvent("message_stop", map[string]any{"type": "message_stop"})
}

// ThinkingBlockStart opens the extended-thinking content block; the block
// carries an empty thinking string like the host's own OpenAI-to-Claude
// translator, and no signature (vendor thinking text is unsigned).
func (e ClaudeEventEmitter) ThinkingBlockStart(index int) []byte {
	return e.ContentBlockStart(index, "thinking", map[string]any{"thinking": ""})
}

// ThinkingDelta streams one partial thinking fragment.
func (e ClaudeEventEmitter) ThinkingDelta(index int, text string) []byte {
	return e.ContentBlockDelta(index, map[string]any{"type": "thinking_delta", "thinking": text})
}

// ResponsesEventEmitter renders canonical OpenAI Responses SSE frames so
// every openai-response stream synthesizer emits byte-identical shapes
// regardless of serving route (FR-006) — the sibling of
// ClaudeEventEmitter/ChatChunkBuilder. Native Responses responses carry a
// creation timestamp synthesizers never observe, so Created falls back to
// render-time now (same policy as ChatChunkBuilder.Created); the terminal
// completed payload always carries the model, matching the non-stream
// ResponsesResult shape.
type ResponsesEventEmitter struct {
	ID       string // response identity carried by every event
	Model    string // model rendered on the terminal completed payload
	Sequence *int64 // optional per-stream monotonically increasing sequence
}

func (e ResponsesEventEmitter) event(name string, payload map[string]any) []byte {
	if e.Sequence != nil {
		*e.Sequence++
		payload["sequence_number"] = *e.Sequence
	}
	return SSEEvent(name, payload)
}

// Created renders the leading response.created announcement.
func (e ResponsesEventEmitter) Created() []byte {
	return e.event("response.created", map[string]any{
		"type": "response.created",
		"response": map[string]any{
			"id": e.ID, "object": "response", "created_at": time.Now().Unix(), "status": "in_progress",
			"background": false, "error": nil, "output": []any{}, "model": e.Model,
		},
	})
}

func (e ResponsesEventEmitter) InProgress() []byte {
	return e.event("response.in_progress", map[string]any{"type": "response.in_progress", "response": map[string]any{
		"id": e.ID, "object": "response", "created_at": time.Now().Unix(), "status": "in_progress", "output": []any{}, "model": e.Model,
	}})
}

// ItemAdded announces one output item before its first delta; item carries
// the block-type-specific fields (message id/role/content, or function_call
// call_id/name/arguments per the canonical call_id-only shape).
func (e ResponsesEventEmitter) ItemAdded(outputIndex int, item map[string]any) []byte {
	return e.event("response.output_item.added", map[string]any{
		"type": "response.output_item.added", "output_index": outputIndex, "item": item,
	})
}

func (e ResponsesEventEmitter) TextPartAdded(itemID string, outputIndex int) []byte {
	return e.event("response.content_part.added", map[string]any{"type": "response.content_part.added", "item_id": itemID, "output_index": outputIndex, "content_index": 0,
		"part": map[string]any{"type": "output_text", "annotations": []any{}, "logprobs": []any{}, "text": ""}})
}

// TextDelta streams one partial output_text delta referencing the
// announced message item by item_id and output_index.
func (e ResponsesEventEmitter) TextDelta(itemID string, outputIndex int, delta string) []byte {
	return e.event("response.output_text.delta", map[string]any{
		"type": "response.output_text.delta", "item_id": itemID, "output_index": outputIndex, "content_index": 0, "delta": delta, "logprobs": []any{},
	})
}

func (e ResponsesEventEmitter) TextDone(itemID string, outputIndex int, text string, status string) [][]byte {
	part := map[string]any{"type": "output_text", "annotations": []any{}, "logprobs": []any{}, "text": text}
	item := map[string]any{"id": itemID, "type": "message", "status": status, "role": "assistant", "content": []any{part}}
	return [][]byte{
		e.event("response.output_text.done", map[string]any{"type": "response.output_text.done", "item_id": itemID, "output_index": outputIndex, "content_index": 0, "text": text, "logprobs": []any{}}),
		e.event("response.content_part.done", map[string]any{"type": "response.content_part.done", "item_id": itemID, "output_index": outputIndex, "content_index": 0, "part": part}),
		e.ItemDone(outputIndex, item),
	}
}

func (e ResponsesEventEmitter) ItemDone(outputIndex int, item any) []byte {
	return e.event("response.output_item.done", map[string]any{"type": "response.output_item.done", "output_index": outputIndex, "item": item})
}

func (e ResponsesEventEmitter) CustomInputDone(itemID string, outputIndex int, input string) []byte {
	return e.event("response.custom_tool_call_input.done", map[string]any{"type": "response.custom_tool_call_input.done", "item_id": itemID, "output_index": outputIndex, "input": input})
}

// ArgsDelta streams one partial function_call_arguments delta referencing
// the announced function_call item by item_id and output_index.
func (e ResponsesEventEmitter) ArgsDelta(itemID string, outputIndex int, delta string) []byte {
	return e.event("response.function_call_arguments.delta", map[string]any{
		"type": "response.function_call_arguments.delta", "item_id": itemID, "output_index": outputIndex, "delta": delta,
	})
}

func (e ResponsesEventEmitter) ArgsDone(itemID string, outputIndex int, arguments string, item any) [][]byte {
	return [][]byte{
		e.event("response.function_call_arguments.done", map[string]any{"type": "response.function_call_arguments.done", "item_id": itemID, "output_index": outputIndex, "arguments": arguments}),
		e.ItemDone(outputIndex, item),
	}
}

// ReasoningItemAdded announces the reasoning item before any of its summary
// deltas, mirroring the host translator's lifecycle so clients that key off
// output_item transitions see one item per thinking run.
func (e ResponsesEventEmitter) ReasoningItemAdded(itemID string, outputIndex int) []byte {
	return e.ItemAdded(outputIndex, ReasoningItemInProgress(itemID))
}

// ReasoningPartAdded opens the item's single summary part.
func (e ResponsesEventEmitter) ReasoningPartAdded(itemID string, outputIndex int) []byte {
	return e.event("response.reasoning_summary_part.added", map[string]any{
		"type":    "response.reasoning_summary_part.added",
		"item_id": itemID, "output_index": outputIndex, "summary_index": 0,
		"part": RespReasoningPart{Type: "summary_text"},
	})
}

// ReasoningSummaryDelta streams one partial reasoning summary fragment.
func (e ResponsesEventEmitter) ReasoningSummaryDelta(itemID string, outputIndex int, delta string) []byte {
	return e.event("response.reasoning_summary_text.delta", map[string]any{
		"type":    "response.reasoning_summary_text.delta",
		"item_id": itemID, "output_index": outputIndex, "summary_index": 0, "delta": delta,
	})
}

// ReasoningSummaryDone closes the summary text, ReasoningPartDone closes the
// summary part, and ReasoningItemDone closes the announced reasoning item
// with the aggregated text — the three terminal transitions of one thinking
// run, emitted together when text, tool calls, or the stream end arrive.
func (e ResponsesEventEmitter) ReasoningSummaryDone(itemID string, outputIndex int, text string) []byte {
	return e.event("response.reasoning_summary_text.done", map[string]any{
		"type":    "response.reasoning_summary_text.done",
		"item_id": itemID, "output_index": outputIndex, "summary_index": 0, "text": text,
	})
}

// ReasoningPartDone closes the summary part with its aggregated text.
func (e ResponsesEventEmitter) ReasoningPartDone(itemID string, outputIndex int, text string) []byte {
	return e.event("response.reasoning_summary_part.done", map[string]any{
		"type":    "response.reasoning_summary_part.done",
		"item_id": itemID, "output_index": outputIndex, "summary_index": 0,
		"part": RespReasoningPart{Type: "summary_text", Text: text},
	})
}

// ReasoningItemDone closes the reasoning item; the payload matches the
// terminal response.completed item (encrypted_content present, one
// summary_text part).
func (e ResponsesEventEmitter) ReasoningItemDone(itemID string, outputIndex int, text string) []byte {
	return e.event("response.output_item.done", map[string]any{
		"type": "response.output_item.done", "output_index": outputIndex,
		"item": NewRespReasoningItem(itemID, text),
	})
}

// Completed renders the terminal response.completed event: status from the
// route's status mapping, usage always attached (F-R6), and output items
// rendered by the caller through OutputAssembler.
func (e ResponsesEventEmitter) Completed(status string, usage ResponsesUsage, output []any) []byte {
	return e.event("response.completed", map[string]any{
		"type": "response.completed",
		"response": map[string]any{
			"id": e.ID, "object": "response", "model": e.Model, "status": status,
			"background": false, "error": nil, "usage": usage, "output": output,
		},
	})
}

// RedactedSnippet bearer-redacts and truncates a payload snippet for error
// messages — never an upstream body echo (FR-011).
func RedactedSnippet(s string) string {
	s = errclass.Redact(s)
	if len(s) > 80 {
		return s[:80] + "..."
	}
	return s
}

// snippetBound bounds redaction work: only the head of an oversized error
// body can reach the 80-char snippet, so every upstream >=400 site
// truncates to this size before scanning (FR-011).
const snippetBound = 4096

// UpstreamStatusError classifies an upstream >=400 response body into one
// kernel used by every adapter and the executor. One kernel keeps bounding
// and redaction from diverging across call sites. The pipeline is ordered
// deliberately:
//
//  1. head-truncate the body to snippetBound;
//  2. scan the FULL head for Cloudflare-challenge vocabulary — the markers
//     ("Just a moment...", "challenge-platform") sit past the 80-character
//     snippet, so only this boundary still holds enough body to see them;
//  3. reduce a JSON error body ({"error":{"message":...,"code":...}}) to
//     its message and safe provider code; when there is no JSON message,
//     a Cloudflare HTML error page yields its <title> as the message —
//     challenge pages are exempt, keeping the raw-body path, because their
//     classification depends on the markup vocabulary a clean title would
//     strip;
//  4. classify per §7 via errclass.FromStatus plus the kernel overlays in
//     ClassifyUpstreamError (challenge reclassification, context-overflow
//     stamp, billing remap).
//
// The snippet the classifier forwards stays 80 characters (FR-011): only
// classification inspects the full head.
func UpstreamStatusError(status int, body []byte) *errclass.Error {
	if len(body) > snippetBound {
		body = body[:snippetBound]
	}
	full := string(body)
	challenge := status == http.StatusForbidden && errclass.IsCloudflareChallengeText(full)
	code, message := upstreamErrorDetails(body)
	if message == "" {
		// Non-JSON failure bodies (observed: Cloudflare HTML error pages,
		// e.g. 503 error 1102 "Worker exceeded resource limits") would
		// otherwise forward the truncated page markup as the message; the
		// page title is the human-readable summary the page itself offers.
		// Challenge pages are exempt — their classification depends on
		// markup vocabulary (challenge platform markers) that a clean title
		// would strip, so those keep the raw-body path.
		if !challenge {
			if title, ok := htmlErrorPageTitle(full); ok {
				message = title
			}
		}
		if message == "" {
			message = full
		}
	}
	return ClassifyUpstreamError(status, code, message)
}

// upstreamErrorDetails extracts the provider message and code from a JSON
// error body. Both the flat shapes ({"message":...,"code":...}) and the
// OpenAI/Anthropic envelope ({"error":{"message":...,"code":...,"type":...}})
// are recognized; the code preference is error.code > root.code >
// error.type > root.type, and the root "type":"error" marker that
// Anthropic-style bodies carry alongside the envelope is dropped as
// unusable. Empty message is the caller's signal to fall back to the
// title/raw paths.
func upstreamErrorDetails(body []byte) (code, message string) {
	var root map[string]json.RawMessage
	if json.Unmarshal(body, &root) != nil || root == nil {
		return "", ""
	}
	stringField := func(fields map[string]json.RawMessage, key string) string {
		var value string
		if raw, ok := fields[key]; ok {
			_ = json.Unmarshal(raw, &value)
		}
		return strings.TrimSpace(value)
	}
	nested := map[string]json.RawMessage(nil)
	if raw := root["error"]; len(raw) > 0 {
		_ = json.Unmarshal(raw, &nested)
	}
	message = stringField(nested, "message")
	if message == "" {
		message = stringField(root, "message")
	}
	code = stringField(nested, "code")
	if code == "" {
		code = stringField(root, "code")
	}
	if code == "" {
		code = stringField(nested, "type")
	}
	if code == "" {
		code = stringField(root, "type")
		if code == "error" {
			code = ""
		}
	}
	if !safeUpstreamErrorCode(code) {
		code = ""
	}
	return code, message
}

// safeUpstreamErrorCode gates which provider codes may ride into an
// envelope: short snake/dot-case token-constants only, never free text or
// the raw body.
func safeUpstreamErrorCode(code string) bool {
	if len(code) == 0 || len(code) > 80 {
		return false
	}
	for _, r := range code {
		if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') ||
			(r >= '0' && r <= '9') || r == '_' || r == '-' || r == '.') {
			return false
		}
	}
	return true
}

// htmlErrorPageTitle extracts the <title> from an HTML error page when the
// body carries one; ok is false for anything that does not look like
// markup, so JSON bodies and plain text keep the raw fallback.
func htmlErrorPageTitle(body string) (string, bool) {
	trimmed := bytes.TrimSpace([]byte(body))
	if len(trimmed) == 0 || trimmed[0] != '<' {
		return "", false
	}
	m := htmlTitleRe.FindSubmatch(trimmed)
	if m == nil {
		return "", false
	}
	title := strings.TrimSpace(string(m[1]))
	if title == "" {
		return "", false
	}
	return title, true
}

// htmlTitleRe matches the <title> element of an HTML error page.
var htmlTitleRe = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)

// isContextOverflowText reports whether an upstream error message carries
// context/token-limit wording. The vocabulary mirrors the host's Codex
// terminal classifier ("context length", "context window", "too many
// tokens", "maximum context") plus the observed gateway shapes beyond it:
// Anthropic's "prompt is too long" and ollama's older runner wording
// "input length exceeds context length" (already covered by "context
// length") and its newer shape "input length (N tokens) exceeds maximum
// allowed length (M tokens)". The classifier only stamps the standard
// "context_length_exceeded" code when this matches; message text is never
// rewritten.
func isContextOverflowText(message string) bool {
	lower := strings.ToLower(message)
	return strings.Contains(lower, "exceeded model token limit") ||
		strings.Contains(lower, "context length") ||
		strings.Contains(lower, "context_length") ||
		strings.Contains(lower, "context window") ||
		strings.Contains(lower, "too many tokens") ||
		strings.Contains(lower, "maximum context") ||
		strings.Contains(lower, "prompt is too long") ||
		strings.Contains(lower, "exceeds maximum allowed length")
}

// ClassifyUpstreamError classifies an upstream protocol error while retaining
// a safe provider code for the executor envelope. The challenge scan and
// JSON/title extraction have already run in UpstreamStatusError; message
// here is the full extracted message — the only text that still holds the
// overflow, billing, and challenge wording past the 80-character snippet.
func ClassifyUpstreamError(status int, code, message string) *errclass.Error {
	if !safeUpstreamErrorCode(code) {
		code = ""
	}
	e := errclass.FromStatus(status, RedactedSnippet(message))
	e.UpstreamCode = code
	// Cloudflare-challenge self-classification: the host routes HTTP 403
	// challenges into its short-backoff cooldown branch, but only when the
	// message carries its vocabulary — and a challenge page puts its markers
	// deep in the HTML, past any snippet window. errclass.FromStatus already
	// catches the vocabulary that survives the snippet; this branch inspects
	// the FULL message, then prefixes the host phrase onto the snippet
	// without widening it (FR-011). Plain 403s keep the default
	// auth-failure treatment.
	if status == http.StatusForbidden && errclass.IsCloudflareChallengeText(message) &&
		!strings.Contains(strings.ToLower(e.Message), "cloudflare challenge") {
		e.Class = errclass.ClassUpstream
		e.Retryable = true
		e.Message = "cloudflare challenge: " + e.Message
	}
	// Context-overflow recognition (host parity: the Codex executor's
	// terminal classifier maps the same vocabulary to its semantic
	// "context_too_large" code): the upstream's overflow wording varies by
	// provider and the observed shapes carry no code at all, so the plugin
	// stamps the standard OpenAI "context_length_exceeded" code onto the
	// envelope — clients key on it to trigger compaction instead of
	// surfacing a dead-end 400. The message text is preserved verbatim and
	// the failure stays non-retryable: retrying or rotating credentials
	// cannot shrink a conversation.
	if isContextOverflowText(message) {
		e.UpstreamCode = "context_length_exceeded"
	}
	// Billing exhaustion (FR-billing): any 400 whose message carries the
	// "insufficient credits" billing wording is re-exposed as 402 — the
	// status both host generations cooldown (30 min) and rotate across. The
	// signature intentionally ignores the provider code key: the upstream
	// has been observed with code "BAD_REQUEST", with no code at all, and
	// generic invalid_request_error bodies for the same depleted-account
	// condition, and the host drops provider codes for cooldown decisions.
	// The 30-minute heartbeat doubles as top-up detection: purchasing
	// credits revives the account within one cooldown window.
	if status == http.StatusBadRequest &&
		strings.Contains(strings.ToLower(message), "insufficient credits") {
		e.Class = errclass.ClassQuota
		e.StatusCode = http.StatusPaymentRequired
		e.UpstreamCode = "insufficient_credits"
		e.Retryable = true
		return e
	}
	switch code {
	case "unsupported_model":
		e.Class = errclass.ClassInvalidModel
		// The host keeps only the message text and routes model-support
		// failures through its vocabulary matcher ("unsupported model", …);
		// feed the pattern verbatim so the failure lands in the per-model
		// state path instead of being treated as a credential-request fault.
		if !strings.Contains(strings.ToLower(e.Message), "unsupported model") {
			e.Message = "unsupported model: " + e.Message
		}
	case "upgrade_required":
		e.Class = errclass.ClassBilling
		e.Retryable = false
	case "cmd_zdr_no_providers":
		e.Class = errclass.ClassUnsupported
		e.Retryable = false
	case "invalid_request_error":
		e.Class = errclass.ClassUnsupported
		e.Retryable = false
	case "authentication_error":
		e.Class = errclass.ClassAuth
	case "rate_limit_error":
		e.Class = errclass.ClassRateLimit
		e.Retryable = true
	case "server_error", "api_error", "overloaded_error":
		if status >= 500 {
			e.Class = errclass.ClassUpstream
			e.Retryable = true
		}
	}
	return e
}

// RetryAfterSeconds parses the delta-seconds form of an upstream Retry-After
// header for the wire retry hint. Only delta-seconds is accepted: an HTTP-date
// cannot be interpreted without clock-skew risk, so it degrades to "no hint"
// rather than to a wrong cooldown. Values are floored to positive ints and
// capped at an hour so a buggy upstream cannot pin a credential indefinitely.
func RetryAfterSeconds(headers http.Header) int {
	if headers == nil {
		return 0
	}
	secs, err := strconv.Atoi(strings.TrimSpace(headers.Get("Retry-After")))
	if err != nil || secs <= 0 {
		return 0
	}
	if secs > 3600 {
		return 3600
	}
	return secs
}

// UpstreamStatusErrorWithHeaders is UpstreamStatusError plus the upstream
// response's Retry-After guidance: the host's conductor times the credential
// cooldown from RetryAfterSeconds and mirrors it into the client response
// header, so a 429 refusal must not be re-treated as an untimed burn.
//
// Retry-hint precedence (ported from the upstream error kernel):
//  1. an upstream Retry-After header (delta-seconds form) always wins;
//  2. failing that, a body message that carries an absolute reset instant
//     ("Your limit resets at <ISO>" — plan-window quota messages) yields the
//     seconds until it: floored to positive ints, hour-capped like the
//     header form so a buggy upstream cannot pin a credential, and an
//     already-passed instant yields no hint;
//  3. only when neither hint exists does the plugin's fixed 30-minute
//     credential_quota probe apply (quota-graded 429s).
//
// Quota-exhaustion policy: a quota-graded 429 (ClassQuota — "quota" or
// "usage limit" wording) with NO hint at all would otherwise drop into the
// host's 1s→2s→4s→…→30min exponential ladder and hammer the account pool.
// ollama.com returns exactly that bare shape for a monthly usage cap (real
// sample: "you (user) have reached your monthly usage limit, add ...", no
// Retry-After header, only a trace id). Recovery from account exhaustion is
// on a payment/month-rollover timescale, so the plugin schedules the
// credential_quota probe at 30 minutes — the same cadence the host itself
// uses for HTTP 402 — capped like every other hint.
func UpstreamStatusErrorWithHeaders(status int, body []byte, headers http.Header) *errclass.Error {
	e := UpstreamStatusError(status, body)
	if e == nil {
		return nil
	}
	secs := RetryAfterSeconds(headers)
	if secs == 0 {
		// The raw head, not e.Message: FR-011 pins the snippet at 80
		// characters, which cuts the observed plan-window instant shape
		// ("... Your limit resets at 2026-11-29T07:36:53.975Z ...") mid-timestamp.
		// Timestamp characters carry no secrets, so scanning the untouched
		// head here cannot leak one.
		if len(body) > snippetBound {
			body = body[:snippetBound]
		}
		secs = retryAfterFromMessage(string(body))
	}
	if secs > 3600 {
		secs = 3600
	}
	e.RetryAfterSeconds = secs
	if e.RetryAfterSeconds == 0 && e.StatusCode == http.StatusTooManyRequests && e.Class == errclass.ClassQuota {
		e.RetryAfterSeconds = quotaExhaustionProbeSeconds
	}
	return e
}

// quotaExhaustionProbeSeconds is the cooldown the plugin schedules for an
// account-level exhaustion 429 that carries no Retry-After header and no
// body reset instant: 30 minutes, the host's own 402 cadence. Recovery is
// not request-driven — a probe sooner cannot succeed, and probing later than
// this only delays detecting a payment that revives the account.
const quotaExhaustionProbeSeconds = 1800

// retryAfterFromMessage extracts "resets at <ISO timestamp>"-style absolute
// instants from a classified upstream message and converts them into
// seconds-from-now; 0 when the message carries none or the instant already
// passed (so the caller can fall back to its own probe cadence).
func retryAfterFromMessage(message string) int {
	m := resetInstantRe.FindStringSubmatch(message)
	if m == nil {
		return 0
	}
	reset, err := time.Parse(time.RFC3339Nano, m[1])
	if err != nil {
		return 0
	}
	secs := int(time.Until(reset).Seconds())
	if secs <= 0 {
		return 0
	}
	return secs
}

// resetInstantRe matches the absolute reset instant in plan-window quota
// messages: "Your limit resets at 2026-11-29T07:36:53.975Z" (the observed
// shape) with tolerant whitespace and offset spellings.
var resetInstantRe = regexp.MustCompile(`(?i)resets?\s+(?:at\s+)?(\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:?\d{2}))`)

// ResponsesUsage is the token-usage block of synthesized Responses
// results and terminal response.completed payloads.
type ResponsesUsage struct {
	InputTokens   int64                   `json:"input_tokens"`
	OutputTokens  int64                   `json:"output_tokens"`
	TotalTokens   int64                   `json:"total_tokens"`
	InputDetails  *ResponsesInputDetails  `json:"input_tokens_details,omitempty"`
	OutputDetails *ResponsesOutputDetails `json:"output_tokens_details,omitempty"`
}

type ResponsesInputDetails struct {
	CachedTokens     *int64 `json:"cached_tokens,omitempty"`
	CacheWriteTokens *int64 `json:"cache_write_tokens,omitempty"`
}

type ResponsesOutputDetails struct {
	ReasoningTokens *int64 `json:"reasoning_tokens,omitempty"`
}

// UsageDetails carries only fields that were present in the source usage.
// Pointer values preserve an explicit zero from an absent field.
type UsageDetails struct {
	CachedTokens     *int64
	CacheWriteTokens *int64
	ReasoningTokens  *int64
}

func ClampSubtract(value int64, parts ...*int64) int64 {
	for _, part := range parts {
		if part != nil {
			value -= *part
		}
	}
	if value < 0 {
		return 0
	}
	return value
}

// NewResponsesUsageFrom builds the struct form of the Responses usage
// block with the majority sum rule: total_tokens is always input+output
// (FR-005/FR-006 consistency), never taken from or left zero beside
// nonzero counts. Shared by every adapter emitting a ResponsesUsage struct
// so the computation cannot diverge.
func NewResponsesUsageFrom(inputTokens, outputTokens int64, details UsageDetails) ResponsesUsage {
	usage := ResponsesUsage{
		InputTokens:  inputTokens,
		OutputTokens: outputTokens,
		TotalTokens:  inputTokens + outputTokens,
	}
	if details.CachedTokens != nil || details.CacheWriteTokens != nil {
		usage.InputDetails = &ResponsesInputDetails{
			CachedTokens: details.CachedTokens, CacheWriteTokens: details.CacheWriteTokens,
		}
	}
	if details.ReasoningTokens != nil {
		usage.OutputDetails = &ResponsesOutputDetails{ReasoningTokens: details.ReasoningTokens}
	}
	return usage
}

// CCUsageFrom renders the Chat Completions usage map with total_tokens
// computed as prompt+completion (FR-005/FR-006 consistency): the same
// majority sum rule as NewResponsesUsageFrom applied to the Chat
// Completions vocabulary. Shared by every adapter emitting a Chat
// Completions usage block so the computation cannot diverge.
func CCUsageFrom(promptTokens, completionTokens int64, details UsageDetails) map[string]any {
	usage := map[string]any{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
		"total_tokens":      promptTokens + completionTokens,
	}
	if details.CachedTokens != nil || details.CacheWriteTokens != nil {
		promptDetails := map[string]any{}
		if details.CachedTokens != nil {
			promptDetails["cached_tokens"] = *details.CachedTokens
		}
		if details.CacheWriteTokens != nil {
			// Mirrors the host's cc usage parser
			// (prompt_tokens_details.cache_creation_tokens), so plugin-carried
			// upstream cache-write tokens survive into usage records instead of
			// being dropped at the cc boundary.
			promptDetails["cache_creation_tokens"] = *details.CacheWriteTokens
		}
		usage["prompt_tokens_details"] = promptDetails
	}
	if details.ReasoningTokens != nil {
		usage["completion_tokens_details"] = map[string]any{"reasoning_tokens": *details.ReasoningTokens}
	}
	return usage
}

// CCToolCallOpeningEntry renders the canonical OPENING tool_calls delta
// entry for a Chat Completions stream: OpenAI puts type on the FIRST
// delta entry only, so it carries index/id/type plus the function name
// and initial arguments fragment; continuation deltas for the same call
// are minimal ({index, function:{arguments}}) and must be built by the
// caller, not through this kernel.
func CCToolCallOpeningEntry(index int, callID, name, argsDelta string) map[string]any {
	return map[string]any{
		"index": index,
		"id":    callID,
		"type":  "function",
		"function": map[string]any{
			"name":      name,
			"arguments": argsDelta,
		},
	}
}

// CompletionEnvelope renders the top-level chat.completion envelope so
// every cross-format converter emits an identical shape (FR-006): one
// choice entry plus prompt/completion usage.
func CompletionEnvelope(id, model string, created int64, choices []map[string]any, usage map[string]any) map[string]any {
	return map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": created,
		"model":   model,
		"choices": choices,
		"usage":   usage,
	}
}

// NewClaudeResult renders the non-stream Anthropic Messages response
// envelope so every claude-target converter emits an identical shape
// regardless of serving route (FR-006) — the Messages sibling of
// CompletionEnvelope/ResponsesResult. One policy per field: content is
// always a JSON array (nil normalizes to []), usage always carries both
// counters, and stop_sequence is never emitted — neither cross-format
// source vocabulary (CC finish_reason, Responses status) carries a stop
// sequence, so the key stays absent instead of null, matching the
// streaming message_delta sibling that omits it entirely. Callers pass
// blocks whose builders already drop empty text parts, so no dead text
// block ships.
func NewClaudeResult(id, model, stopReason string, inputTokens, outputTokens int64, cacheRead, cacheCreation *int64, content []map[string]any) map[string]any {
	if content == nil {
		content = []map[string]any{}
	}
	return map[string]any{
		"id":          id,
		"type":        "message",
		"role":        "assistant",
		"model":       model,
		"content":     content,
		"stop_reason": stopReason,
		"usage":       ClaudeUsage(inputTokens, outputTokens, cacheRead, cacheCreation),
	}
}

func ClaudeUsage(input, output int64, cacheRead, cacheWrite *int64) map[string]any {
	usage := map[string]any{"input_tokens": input, "output_tokens": output}
	if cacheRead != nil {
		usage["cache_read_input_tokens"] = *cacheRead
	}
	if cacheWrite != nil {
		usage["cache_creation_input_tokens"] = *cacheWrite
	}
	return usage
}

// ResponsesResult is the non-stream Responses result body synthesized
// for openai-response clients; one shared shape keeps the Chat
// Completions and Messages routes byte-identical in structure
// (including the model field).
type ResponsesResult struct {
	ID     string         `json:"id"`
	Object string         `json:"object"`
	Model  string         `json:"model"`
	Status string         `json:"status"`
	Output []any          `json:"output"`
	Usage  ResponsesUsage `json:"usage"`
}

// RespTool is one Responses function tool.
type RespTool struct {
	Type        string          `json:"type"` // always "function"
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Format      json.RawMessage `json:"format,omitempty"`
	Namespace   string          `json:"namespace,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
	Tools       []RespTool      `json:"tools,omitempty"`
}

// ResponsesRequest decodes an inbound OpenAI Responses request body
// (superset of what each adapter reads). Instructions is a JSON string,
// Input a JSON string or item array.
type ResponsesRequest struct {
	Instructions    json.RawMessage `json:"instructions"`
	Input           json.RawMessage `json:"input"`
	MaxOutputTokens *int64          `json:"max_output_tokens"`
	Tools           []RespTool      `json:"tools"`
	ToolChoice      json.RawMessage `json:"tool_choice"`
	Text            *struct {
		Format json.RawMessage `json:"format"`
	} `json:"text,omitempty"`
	StreamOptions     json.RawMessage `json:"stream_options,omitempty"`
	ParallelToolCalls *bool           `json:"parallel_tool_calls"`
	Stream            bool            `json:"stream"`
	Temperature       *float64        `json:"temperature"`
	TopP              *float64        `json:"top_p"`
	Reasoning         *struct {
		Effort string `json:"effort"`
	} `json:"reasoning"`
}

// DecodeInstructions resolves the instructions field (FR-005): absent or
// null yields "", a JSON string decodes to its value, and any other
// shape is a translation failure. One kernel serves both Responses-source
// builders so the wording and policy cannot diverge again.
func (r *ResponsesRequest) DecodeInstructions() (string, *errclass.Error) {
	if !HasContent(r.Instructions) {
		return "", nil
	}
	var instr string
	if err := json.Unmarshal(r.Instructions, &instr); err != nil {
		return "", errclass.Translation("instructions must be a string")
	}
	return instr, nil
}

// DecodeInputItems decodes the input field into item form: an item array
// passes through, a plain JSON string surfaces as one synthesized
// user-message item carrying the raw string bytes — each builder's
// message pipeline renders it exactly as its former inline string branch
// did, including dropping the empty string — absent or null decodes to
// zero items, and a single object with item identity normalizes to a
// one-item array. Anything else is a translation failure. One kernel owns
// the string-or-items discrimination for both Responses-source builders so
// it cannot diverge again.
func (r *ResponsesRequest) DecodeInputItems() ([]RespItem, *errclass.Error) {
	if !HasContent(r.Input) {
		return nil, nil
	}
	var s string
	if err := json.Unmarshal(r.Input, &s); err == nil {
		return []RespItem{{Type: "message", Role: "user", Content: r.Input}}, nil
	}
	var items []RespItem
	outerErr := json.Unmarshal(r.Input, &items)
	if outerErr != nil {
		// A single object normalizes to a one-item array: clients that
		// forget the array wrapper still deliver a usable item, and the
		// content survives instead of being rejected (no silent drop,
		// FR-005 — this is strictly safer than CPA's gjson leniency,
		// which silently ignores a non-string non-array input). An object
		// that carries no item identity (no type, role, or content — the
		// same test NormalizeResponsesItemType applies) is not an item,
		// so it keeps the descriptive failure below.
		var one RespItem
		if err := json.Unmarshal(r.Input, &one); err != nil {
			return nil, errclass.Translation("input must be a string or an array of items: " + outerErr.Error())
		}
		if kind := NormalizeResponsesItemType(one); kind == "" {
			return nil, errclass.Translation("input must be a string or an array of items: " + outerErr.Error())
		} else if one.Type == "" {
			// Compact-item default, same as the array form would apply.
			one.Type = kind
		}
		items = []RespItem{one}
	}
	return items, nil
}

// RespItem is one Responses input/output item (message, function_call,
// or function_call_output). ID carries the item identity of synthesized
// terminal message items (FR-006 sibling parity: the Chat Completions
// and Messages routes emit the same "id" the streaming
// response.output_item.added announcement used); function_call items stay
// call_id-only per the documented canonical shape.
type RespItem struct {
	Type    string          `json:"type"`
	ID      string          `json:"id,omitempty"`
	Role    string          `json:"role,omitempty"`
	Content json.RawMessage `json:"content,omitempty"`
	CallID  string          `json:"call_id,omitempty"`
	Name    string          `json:"name,omitempty"`
	// Arguments and Input are FlexJSONString: the Responses wire declares
	// them as strings, but clients that pre-encode a JSON *value* here must
	// not fail the whole item-array decode (CPA's gjson tolerance).
	Arguments FlexJSONString `json:"arguments,omitempty"`
	Input     FlexJSONString `json:"input,omitempty"`
	Namespace string         `json:"namespace,omitempty"`
	Status    string         `json:"status,omitempty"`
	Tools     []RespTool     `json:"tools,omitempty"`
	// Output is a JSON string or an array of text parts. Kept raw so either
	// shape decodes; FunctionCallOutputContent flattens it for upstream.
	Output  json.RawMessage `json:"output,omitempty"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary,omitempty"`
}

// FlexJSONString decodes a JSON string as that string, and any other JSON
// value as its canonical compact JSON text — byte-for-byte what
// encoding/json parsed. It is the CPA gjson-parity decoder for Responses
// item fields the wire declares as strings (`tool_calls`-style
// function-call arguments, custom tool input): stacking clients that
// pre-encode a JSON *object* there keep moving instead of failing the
// whole item-array decode, and the raw value survives to the target wire
// where the upstream owns the verdict. JSON null leaves the zero value so
// omitempty semantics hold. Marshaling is plain string encoding, so item
// re-serialization keeps emitting a string field.
type FlexJSONString string

func (f *FlexJSONString) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if string(trimmed) == "null" {
		return nil
	}
	if len(trimmed) > 0 && trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		*f = FlexJSONString(s)
		return nil
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, trimmed); err != nil {
		return err
	}
	*f = FlexJSONString(buf.String())
	return nil
}

// ResponsesToolContext is immutable request-local provenance used to reverse
// the function-shaped transport of Responses custom tools. It is deliberately
// passed by the caller; no package-global name registry can leak classifications
// between concurrent requests that happen to use the same tool name.
type ResponsesToolContext struct {
	kinds      map[string]string
	byChatName map[string]ResponsesToolIdentity
	byIdentity map[string]ResponsesToolIdentity
	localCount map[string]int
}

// ResponsesToolIdentity is the lossless identity of one flat or one-level
// namespaced Responses declaration and its deterministic Chat name.
type ResponsesToolIdentity struct {
	Kind      string
	Name      string
	Namespace string
	ChatName  string
}

// NewResponsesToolContext records the winning flat tool declaration by name.
// Namespace tools are rejected by the request translator because this adapter
// cannot preserve their identity without lossy flattening.
func NewResponsesToolContext(request []byte) ResponsesToolContext {
	var req ResponsesRequest
	_ = json.Unmarshal(request, &req)
	c, _, _ := BuildResponsesToolContextCPA(&req, "Chat Completions")
	return c
}

func emptyResponsesToolContext() ResponsesToolContext {
	return ResponsesToolContext{
		kinds: make(map[string]string), byChatName: make(map[string]ResponsesToolIdentity),
		byIdentity: make(map[string]ResponsesToolIdentity), localCount: make(map[string]int),
	}
}

// BuildResponsesToolContext validates and flattens Responses declarations for
// a Chat Completions target. Top-level tools and additional_tools input items
// share one first-seen deduplication pass; conflicting aliases are rejected.
func BuildResponsesToolContext(req *ResponsesRequest, target string) (ResponsesToolContext, []CCTool, *errclass.Error) {
	return buildResponsesToolContext(req, target, true)
}

// BuildResponsesToolContextCPA applies CPA v7.3.15's compatibility policy:
// declarations unsupported by Chat Completions are skipped, and custom grammar
// is downgraded to the same freeform {input:string} transport as text format.
// Namespace identity/collision checks remain fail-closed.
func BuildResponsesToolContextCPA(req *ResponsesRequest, target string) (ResponsesToolContext, []CCTool, *errclass.Error) {
	return buildResponsesToolContext(req, target, false)
}

func buildResponsesToolContext(req *ResponsesRequest, target string, strict bool) (ResponsesToolContext, []CCTool, *errclass.Error) {
	c := emptyResponsesToolContext()
	if req == nil {
		return c, nil, nil
	}
	declarations := append([]RespTool(nil), req.Tools...)
	items, eErr := req.DecodeInputItems()
	if eErr != nil {
		return c, nil, eErr
	}
	for _, item := range items {
		if item.Type == "additional_tools" {
			declarations = append(declarations, item.Tools...)
		}
	}
	var out []CCTool
	seenSchema := make(map[string][]byte)
	add := func(tool RespTool, namespace string) *errclass.Error {
		kind := strings.TrimSpace(tool.Type)
		if kind != "function" && kind != "custom" {
			if !strict {
				return nil
			}
			return unsupportedResponsesTool(fmt.Sprintf("unsupported Responses tool type %q for %s", kind, target))
		}
		name := strings.TrimSpace(tool.Name)
		if name == "" {
			return unsupportedResponsesTool("Responses tool name is required")
		}
		chatName := name
		if namespace != "" {
			chatName = namespace + "__" + name
		}
		if len(chatName) > 64 {
			return unsupportedResponsesTool("Responses tool name exceeds the 64-byte Chat Completions limit")
		}
		id := ResponsesToolIdentity{Kind: kind, Name: name, Namespace: namespace, ChatName: chatName}
		key := namespace + "\x00" + name
		var schema json.RawMessage
		if kind == "custom" {
			if HasContent(tool.Format) {
				var format struct {
					Type string `json:"type"`
				}
				if json.Unmarshal(tool.Format, &format) != nil || (strict && format.Type != "text") {
					return unsupportedResponsesTool("custom tool format is unsupported; only text format translates to Chat Completions")
				}
			}
			schema = json.RawMessage(`{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}`)
		} else {
			schema = ObjectSchema(tool.Parameters)
		}
		fn := CCFunction{Name: chatName, Description: tool.Description, Parameters: schema, Strict: tool.Strict}
		encoded, _ := json.Marshal(fn)
		if previous, ok := seenSchema[key]; ok {
			if existing := c.byIdentity[key]; existing.Kind != kind || !bytes.Equal(previous, encoded) {
				return unsupportedResponsesTool("conflicting duplicate Responses tool declaration")
			}
			return nil
		}
		if existing, ok := c.byChatName[chatName]; ok && (existing.Namespace != namespace || existing.Name != name) {
			return unsupportedResponsesTool("Responses tool declarations collide after namespace flattening")
		}
		seenSchema[key] = encoded
		c.byIdentity[key], c.byChatName[chatName], c.kinds[chatName] = id, id, kind
		c.localCount[name]++
		out = append(out, CCTool{Type: "function", Function: fn})
		return nil
	}
	for _, tool := range declarations {
		if tool.Type == "namespace" {
			ns := strings.TrimSpace(tool.Name)
			if ns == "" {
				return c, nil, unsupportedResponsesTool("Responses namespace name is required")
			}
			for _, child := range tool.Tools {
				if child.Type == "namespace" || len(child.Tools) > 0 {
					return c, nil, unsupportedResponsesTool("nested Responses namespaces are unsupported")
				}
				if e := add(child, ns); e != nil {
					return c, nil, e
				}
			}
			continue
		}
		if len(tool.Tools) > 0 {
			return c, nil, unsupportedResponsesTool("builtin or nested Responses tools are unsupported")
		}
		if e := add(tool, ""); e != nil {
			return c, nil, e
		}
	}
	return c, out, nil
}

func unsupportedResponsesTool(message string) *errclass.Error {
	return &errclass.Error{Class: errclass.ClassUnsupported, StatusCode: 400, Message: message}
}

// ResolveCall maps a Responses identity to the emitted Chat identity. Bare
// local names are rejected when more than one namespace declares them.
func (c ResponsesToolContext) ResolveCall(namespace, name string) (ResponsesToolIdentity, *errclass.Error) {
	if namespace == "" && c.localCount[name] > 1 {
		return ResponsesToolIdentity{}, unsupportedResponsesTool("ambiguous bare Responses tool name")
	}
	if id, ok := c.byIdentity[namespace+"\x00"+name]; ok {
		return id, nil
	}
	if namespace == "" && c.localCount[name] == 1 {
		for _, id := range c.byIdentity {
			if id.Name == name {
				return id, nil
			}
		}
	}
	return ResponsesToolIdentity{}, unsupportedResponsesTool("Responses tool call does not match a declaration")
}

// ResolveCallPassthrough is the CPA-parity call-name ladder: a call whose
// declaration is missing never fails, the name passes through upstream
// (canonicalName's terminal fallback in CPA's responses_tool_index.go).
// Declared identities win their chat name; namespaced passthrough keeps
// this repo's ns__name convention, with CPA's avoidAlias guard: a qualified
// candidate that collides with a *declared* flat tool name gets a "_1"
// suffix rather than silently aliasing onto that other tool's identity —
// build-time collision checking only compares declarations with each
// other, never a runtime call name against declarations.
func (c ResponsesToolContext) ResolveCallPassthrough(namespace, name string) string {
	if id, ok := c.byIdentity[namespace+"\x00"+name]; ok {
		return id.ChatName
	}
	if namespace == "" {
		if c.localCount[name] == 1 {
			for _, id := range c.byIdentity {
				if id.Name == name {
					return id.ChatName
				}
			}
		}
		// Ambiguous or undeclared bare names pass through bare: no
		// namespace exists to qualify with, and upstream owns the verdict.
		return name
	}
	candidate := namespace + "__" + name
	if _, taken := c.byChatName[candidate]; !taken {
		return candidate
	}
	for i := 1; ; i++ {
		variant := fmt.Sprintf("%s_%d", candidate, i)
		if _, taken := c.byChatName[variant]; !taken {
			return variant
		}
	}
}

func (c ResponsesToolContext) ResolveChatName(name string) (ResponsesToolIdentity, bool) {
	id, ok := c.byChatName[name]
	return id, ok
}

func (c ResponsesToolContext) IsCustom(name string) bool { return c.kinds[name] == "custom" }

// ClassifyStreamedName classifies an accumulated streamed function name from
// request-local declarations. exact is authoritative (even when the exact name
// is also a prefix of another declaration); wait means the name is a strict
// prefix of at least one declaration and needs more chunks. A non-exact,
// non-waiting name is unknown and callers conservatively treat it as function.
func (c ResponsesToolContext) ClassifyStreamedName(name string) (kind string, exact, wait bool) {
	if kind, exact = c.kinds[name]; exact {
		return kind, true, false
	}
	for candidate := range c.kinds {
		if strings.HasPrefix(candidate, name) && candidate != name {
			return "", false, true
		}
	}
	return "", false, false
}

// WrapCustomToolInput encodes freeform custom input into the object schema used
// on the Chat Completions transport leg.
func WrapCustomToolInput(input string) string {
	b, _ := json.Marshal(struct {
		Input string `json:"input"`
	}{Input: input})
	return string(b)
}

// UnwrapCustomToolInput strictly decodes the transport wrapper. A malformed,
// missing, or non-string input is a safe translation error and never echoes the
// argument payload.
func UnwrapCustomToolInput(arguments string) (string, *errclass.Error) {
	var wrapper struct {
		Input *string `json:"input"`
	}
	if err := json.Unmarshal([]byte(arguments), &wrapper); err != nil || wrapper.Input == nil {
		return "", errclass.Translation("custom tool arguments must be an object with string input")
	}
	return *wrapper.Input, nil
}

// CCFunction is one Chat Completions tool function definition (decode and
// emit; omitempty keeps absent descriptions/parameters off the wire).
type CCFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

// CCToolCall is one Chat Completions tool call (decode and emit).
type CCToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// CCMessage is one Chat Completions message.
type CCMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"` // string or typed parts
	ToolCalls  []CCToolCall    `json:"tool_calls"`
	ToolCallID string          `json:"tool_call_id"`
}

// CCTool is one Chat Completions tool definition.
type CCTool struct {
	Type     string     `json:"type"`
	Function CCFunction `json:"function"`
}

// ChatCompletionsRequest decodes an inbound Chat Completions request
// (superset of what each adapter reads).
type ChatCompletionsRequest struct {
	Messages            []CCMessage     `json:"messages"`
	MaxTokens           *int64          `json:"max_tokens"`
	MaxCompletionTokens *int64          `json:"max_completion_tokens"`
	Stop                json.RawMessage `json:"stop"`
	Tools               []CCTool        `json:"tools"`
	ToolChoice          json.RawMessage `json:"tool_choice"`
	ParallelToolCalls   *bool           `json:"parallel_tool_calls"`
	Stream              bool            `json:"stream"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	ReasoningEffort     string          `json:"reasoning_effort"`
	ResponseFormat      json.RawMessage `json:"response_format"`
	StreamOptions       json.RawMessage `json:"stream_options"`
}

// JoinTexts concatenates the string values stored under "text" across
// content parts/blocks in order, skipping non-string members — one kernel
// for every adapter that flattens typed parts into plain text (FR-005).
func JoinTexts(parts []map[string]any) string {
	var b strings.Builder
	for _, p := range parts {
		if t, ok := p["text"].(string); ok {
			b.WriteString(t)
		}
	}
	return b.String()
}

// ContentPart is one OpenAI-style content part decoded by
// DecodeStringOrParts: a text part (ImageURL empty) or an image part
// carrying its resolved URL.
type ContentPart struct {
	Text     string
	ImageURL string // resolved image URL; empty for text parts
}

// DecodeStringOrParts is THE shared string-or-parts kernel owning the
// empty-input policy for every target route (F5 route parity): an absent
// or null field, an empty JSON string, and empty-text parts all decode to
// zero parts, so identical inbound bodies drop identically instead of one
// route shipping dead parts upstream while siblings drop the message.
// Unknown part types are ClassUnsupported naming targetLabel; malformed
// shapes are ClassTranslation. One kernel serves responses/contentParts,
// messages/contentParts, and chatcompletions/respContent so the policy
// cannot diverge again.
func DecodeStringOrParts(raw json.RawMessage, targetLabel string) ([]ContentPart, *errclass.Error) {
	if !HasContent(raw) {
		return nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if s == "" {
			return nil, nil
		}
		return []ContentPart{{Text: s}}, nil
	}
	var parts []struct {
		Type     string          `json:"type"`
		Text     string          `json:"text"`
		ImageURL json.RawMessage `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil, errclass.Translation("malformed message content: " + err.Error())
	}
	var out []ContentPart
	for _, p := range parts {
		if !IsContentPartType(p.Type) {
			return nil, ValidateContentPart(p.Type, targetLabel)
		}
		if p.Type == "image_url" || p.Type == "input_image" {
			url, eErr := OpenAIImageURL(p.ImageURL)
			if eErr != nil {
				return nil, eErr
			}
			out = append(out, ContentPart{ImageURL: url})
			continue
		}
		if p.Text != "" { // uniform DROP policy: no dead text parts upstream
			out = append(out, ContentPart{Text: p.Text})
		}
	}
	return out, nil
}

// ClaudeBlocksFromOpenAI normalizes an OpenAI-style content field (JSON
// string or typed parts) into Anthropic content blocks preserving
// per-part order (FR-005 multimodal preservation): text parts become
// text blocks, image parts image sources. THE Claude-blocks kernel for
// every route emitting Anthropic blocks from openai-style content: it
// owns validation and the empty-input policy — empties dropped uniformly
// on every route (F5 parity), unknown types rejected descriptively
// naming target. One kernel serves messages/contentParts and
// chatcompletions/ccContentToBlocks so the policy cannot diverge again.
func ClaudeBlocksFromOpenAI(raw json.RawMessage, target string) ([]map[string]any, *errclass.Error) {
	parts, eErr := DecodeStringOrParts(raw, target)
	if eErr != nil {
		return nil, eErr
	}
	var blocks []map[string]any
	for _, p := range parts {
		if p.ImageURL != "" {
			src, eErr := ImageSource(p.ImageURL)
			if eErr != nil {
				return nil, eErr
			}
			blocks = append(blocks, src)
			continue
		}
		blocks = append(blocks, map[string]any{"type": "text", "text": p.Text})
	}
	return blocks, nil
}

// ToolResultErrorPrefix marks tool results that arrived with is_error set;
// every Claude-source translator applies it so the flag is never silently
// erased (FR-005).
const ToolResultErrorPrefix = "[error] "

// ClaudeTool is one Anthropic Messages tool definition (decode-only).
type ClaudeTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
}

// ClaudeThinking is the Anthropic extended-thinking request control
// (decode-only).
type ClaudeThinking struct {
	Type         string `json:"type"`
	BudgetTokens int64  `json:"budget_tokens"`
}

// ThinkingEnabled reports whether an Anthropic thinking control requests
// extended thinking: present with type "enabled" (FR-005). One kernel
// serves every adapter gating on the control so the check cannot diverge.
func ThinkingEnabled(t *ClaudeThinking) bool {
	return t != nil && t.Type == "enabled"
}

// ClaudeBlock is one normalized Anthropic Messages content block produced
// by DecodeClaudeMessages: Kind carries the wire "type" and only the
// fields that kind uses are populated. Image URLs arrive pre-resolved
// through ClaudeImageURL; tool_use Input and tool_result Result stay raw
// so each target renderer applies its own vocabulary and policies.
type ClaudeBlock struct {
	Kind    string          // text, image, tool_use, tool_result, thinking, redacted_thinking, or an unknown wire type
	Text    string          // text blocks
	URL     string          // image blocks: resolved http(s)/data URL
	CallID  string          // tool_use "id" / tool_result "tool_use_id"
	Name    string          // tool_use name
	Input   json.RawMessage // tool_use arguments (absent → nil)
	Result  json.RawMessage // tool_result payload (string or block array)
	IsError bool            // tool_result is_error flag
}

// ClaudeMessageRecord is one Anthropic Messages message turn: Content is
// set when the wire content was a JSON string, Blocks when it was a block
// array; absent/null content sets neither.
type ClaudeMessageRecord struct {
	Role    string
	Content string
	Blocks  []ClaudeBlock
}

// ClaudeRequestRecord is the normalized decode of an inbound Anthropic
// Messages request body (FR-005): envelope fields resolved once — max
// tokens defaulted per ClaudeMaxTokens, system flattened per
// ClaudeSystemText, tool_choice classified per DecodeToolChoice — so
// every Claude-source translator decodes identically and keeps only
// target-shape rendering local.
type ClaudeRequestRecord struct {
	MaxTokens      int64
	System         string
	Messages       []ClaudeMessageRecord
	StopSequences  []string
	Tools          []ClaudeTool
	ToolChoiceKind string
	ToolChoiceName string
	Thinking       *ClaudeThinking
	Stream         bool
	Temperature    *float64
	TopP           *float64
}

// claudeWireMessage mirrors the inbound Anthropic message shape (decode-only).
type claudeWireMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"` // string or block array
}

// claudeWireBlock mirrors the inbound Anthropic block shape (decode-only).
type claudeWireBlock struct {
	Type   string `json:"type"`
	Text   string `json:"text"`
	Source *struct {
		Type      string `json:"type"` // base64 | url
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		URL       string `json:"url"`
	} `json:"source"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"` // tool_result payload: string or blocks
	IsError   bool            `json:"is_error"`
}

// DecodeClaudeMessages decodes an inbound Anthropic Messages request body
// into a ClaudeRequestRecord. It is THE Claude-request kernel for every
// adapter translating claude source (FR-005): one decoder owns malformed-
// input classification (all ClassTranslation) and wording — broken JSON,
// non-string/non-array message content, undecodable block elements, image
// sources (via ClaudeImageURL validation) — so the sibling routes cannot
// diverge again. Unknown block types and roles are recorded verbatim:
// rejecting them names the TARGET endpoint and stays with the renderer.
func DecodeClaudeMessages(body json.RawMessage) (*ClaudeRequestRecord, *errclass.Error) {
	var env struct {
		MaxTokens     int64               `json:"max_tokens"`
		System        json.RawMessage     `json:"system"`
		Messages      []claudeWireMessage `json:"messages"`
		StopSequences []string            `json:"stop_sequences"`
		Tools         []ClaudeTool        `json:"tools"`
		ToolChoice    json.RawMessage     `json:"tool_choice"`
		Thinking      *ClaudeThinking     `json:"thinking"`
		Stream        bool                `json:"stream"`
		Temperature   *float64            `json:"temperature"`
		TopP          *float64            `json:"top_p"`
	}
	if err := json.Unmarshal(body, &env); err != nil {
		return nil, errclass.Translation("malformed claude request JSON: " + err.Error())
	}
	kind, name, eErr := DecodeToolChoice(env.ToolChoice)
	if eErr != nil {
		return nil, eErr
	}
	system, eErr := ClaudeSystemText(env.System)
	if eErr != nil {
		return nil, eErr
	}
	rec := &ClaudeRequestRecord{
		MaxTokens:      ClaudeMaxTokens(env.MaxTokens),
		System:         system,
		StopSequences:  env.StopSequences,
		Tools:          env.Tools,
		ToolChoiceKind: kind,
		ToolChoiceName: name,
		Thinking:       env.Thinking,
		Stream:         env.Stream,
		Temperature:    env.Temperature,
		TopP:           env.TopP,
	}
	for _, wm := range env.Messages {
		m := ClaudeMessageRecord{Role: wm.Role}
		if HasContent(wm.Content) {
			var s string
			if json.Unmarshal(wm.Content, &s) == nil {
				m.Content = s
			} else {
				blocks, eErr := decodeClaudeBlocks(wm.Content)
				if eErr != nil {
					return nil, eErr
				}
				m.Blocks = blocks
			}
		}
		rec.Messages = append(rec.Messages, m)
	}
	return rec, nil
}

// decodeClaudeBlocks normalizes one block-array message content field.
// A well-formed JSON value that is neither string nor array fails with
// the canonical shape error; an undecodable element fails with the
// canonical block error — never silently dropped (FR-005).
func decodeClaudeBlocks(raw json.RawMessage) ([]ClaudeBlock, *errclass.Error) {
	var elems []json.RawMessage
	if err := json.Unmarshal(raw, &elems); err != nil {
		return nil, errclass.Translation("message content must be a string or an array of blocks")
	}
	blocks := make([]ClaudeBlock, 0, len(elems))
	for _, elem := range elems {
		var wb claudeWireBlock
		if err := json.Unmarshal(elem, &wb); err != nil {
			return nil, errclass.Translation("malformed content block")
		}
		blk := ClaudeBlock{
			Kind: wb.Type, Text: wb.Text,
			Name: wb.Name, Input: wb.Input,
			Result: wb.Content, IsError: wb.IsError,
		}
		switch wb.Type {
		case "image":
			if wb.Source == nil {
				return nil, errclass.Translation("image block missing source")
			}
			url, eErr := ClaudeImageURL(wb.Source.Type, wb.Source.URL, wb.Source.MediaType, wb.Source.Data)
			if eErr != nil {
				return nil, eErr
			}
			blk.URL = url
		case "tool_use":
			blk.CallID = wb.ID
		case "tool_result":
			blk.CallID = wb.ToolUseID
		}
		blocks = append(blocks, blk)
	}
	return blocks, nil
}

// OpenAIImageURL extracts the image URL from an OpenAI-style content part:
// {"url": ...} object form or plain string form. An empty or absent URL is
// a translation failure.
func OpenAIImageURL(raw json.RawMessage) (string, *errclass.Error) {
	var url string
	if len(raw) > 0 {
		var obj struct {
			URL string `json:"url"`
		}
		if json.Unmarshal(raw, &obj) == nil && obj.URL != "" {
			return obj.URL, nil
		}
		json.Unmarshal(raw, &url)
	}
	if url == "" {
		return "", errclass.Translation("image content part missing url")
	}
	return url, nil
}

// UnsupportedFormat reports a source protocol no translator in the calling
// adapter handles, naming the target endpoint.
func UnsupportedFormat(format, target string) *errclass.Error {
	return &errclass.Error{
		Class: errclass.ClassUnsupported,
		// 422: the request body uses a source protocol the target endpoint
		// cannot represent — request-scoped, so the host must exempt it
		// from credential cooldown/rotation.
		StatusCode: 422,
		Message:    fmt.Sprintf("source protocol %q cannot be translated to %s", format, target),
	}
}

// UnsupportedPartType reports a client content-block/part type the target
// endpoint cannot represent (ClassUnsupported; FR-005 explicit policy).
func UnsupportedPartType(partType, target string) *errclass.Error {
	return &errclass.Error{
		Class: errclass.ClassUnsupported,
		// 422: a client content-block/part type the endpoint cannot
		// represent is request-scoped; an explicit status keeps the host
		// from reading it as a 500 credential failure.
		StatusCode: 422,
		Message:    fmt.Sprintf("unsupported content block type %q for %s", partType, target),
	}
}

// NormalizeResponsesItemType implements the OpenAI Responses compact-item
// default: an item with no type but a role or content is a message.
// Completely empty items (no type, role, or content) return "" so callers
// can skip them instead of failing the request.
func NormalizeResponsesItemType(item RespItem) string {
	t := strings.TrimSpace(item.Type)
	if t != "" {
		return t
	}
	if item.Role != "" || HasContent(item.Content) {
		return "message"
	}
	return ""
}

// translatedResponsesItemKinds lists the Responses input item kinds the
// adapters convert into their target wire; every other kind is skipped
// (CPA request-path parity).
var translatedResponsesItemKinds = map[string]bool{
	"message": true, "function_call": true, "custom_tool_call": true,
	"function_call_output": true, "custom_tool_call_output": true,
	"reasoning": true, "additional_tools": true,
}

// SkippedResponsesItemTypes tallies, in first-seen order, the input item
// types a Responses-source builder will skip as unmapped execution records
// (CPA-parity). Digest-safe observability input for the executor's debug
// bridge: only type strings cross the surface, never content. Returns nil
// when nothing skips or the body is not a decodable Responses request.
func SkippedResponsesItemTypes(body []byte) []string {
	var req ResponsesRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil
	}
	items, eErr := req.DecodeInputItems()
	if eErr != nil {
		return nil
	}
	var out []string
	for _, item := range items {
		kind := NormalizeResponsesItemType(item)
		if kind == "" || translatedResponsesItemKinds[kind] {
			continue
		}
		out = append(out, kind)
	}
	return out
}

// IsContentPartType reports whether an OpenAI-style content part type is
// accepted, covering both Chat Completions names (text, image_url) and
// their Responses-flavored aliases (input_text, output_text, input_image)
// so identical client bodies succeed on every route.
func IsContentPartType(partType string) bool {
	switch partType {
	case "text", "input_text", "output_text", "image_url", "input_image":
		return true
	}
	return false
}

// ValidateContentPart rejects an unknown OpenAI-style content part type
// as unsupported_protocol_or_parameter (FR-009; round-9 precedent:
// unsupported parameter values are unsupported, not malformed JSON),
// naming the target endpoint. One kernel serves all three adapters so
// the error class cannot diverge again.
func ValidateContentPart(partType, target string) *errclass.Error {
	return &errclass.Error{
		Class:   errclass.ClassUnsupported,
		Message: fmt.Sprintf("unsupported content part type %q for %s", partType, target),
	}
}

// ValidateRole rejects a message role no translator in the calling
// adapter handles, same FR-009 class and rationale as ValidateContentPart.
func ValidateRole(role, target string) *errclass.Error {
	return &errclass.Error{
		Class:   errclass.ClassUnsupported,
		Message: fmt.Sprintf("unsupported message role %q for %s", role, target),
	}
}

// SystemImageRejected reports image content inside a system/instruction
// message, which no target protocol can represent (FR-005). One kernel
// serves every adapter so the wording cannot diverge again.
func SystemImageRejected() *errclass.Error {
	return errclass.Translation("system messages cannot carry image content")
}

// outputTextPart is one content part of a synthesized assistant message
// item.
type outputTextPart struct {
	Type        string `json:"type"` // always "output_text"
	Text        string `json:"text"`
	Annotations []any  `json:"annotations,omitempty"`
	Logprobs    []any  `json:"logprobs,omitempty"`
}

// OutputAssembler aggregates Responses output items — ONE assistant
// message item carrying all observed text plus function_call items in
// arrival order — for every Responses-output synthesis site, streaming and
// non-streaming, Messages-source and Chat-Completions-source alike
// (FR-006 mode/route parity). Placement collapses two former per-site
// mechanics into one rule: a site that called ReserveTextSlot gets the
// message at the first text observation's slot (filled even when the
// aggregated text is empty — Messages-source semantics); a site that
// never reserves gets the Chat Completions placement (message leads, and
// only when text is non-empty). Render materializes the array once, at
// terminal time.
type OutputAssembler struct {
	messageID     string          // identity carried by the message item
	items         []any           // rendered items in insertion order
	textSlot      int             // reserved message position, -1 until reserved
	text          strings.Builder // aggregated message text
	messageStatus string
}

// NewOutputAssembler binds an assembler to the response identity the
// synthesized message item carries.
func NewOutputAssembler(messageID string) *OutputAssembler {
	return &OutputAssembler{messageID: messageID, textSlot: -1, items: make([]any, 0)}
}

// SetMessageID updates the assistant message identity without changing the
// response identity or output placement.
func (a *OutputAssembler) SetMessageID(messageID string)  { a.messageID = messageID }
func (a *OutputAssembler) SetMessageStatus(status string) { a.messageStatus = status }

// ReserveTextSlot pins the message item's position at the current end of
// the output array so later function_call items cannot displace it;
// idempotent — only the first call reserves.
func (a *OutputAssembler) ReserveTextSlot() {
	if a.textSlot >= 0 {
		return
	}
	a.textSlot = len(a.items)
	a.items = append(a.items, nil)
}

// AddText appends one text fragment to the aggregated message.
func (a *OutputAssembler) AddText(fragment string) {
	a.text.WriteString(fragment)
}

// AppendFunctionCall adds one function_call item in arrival order;
// arguments pass through verbatim — callers apply the absent-arguments
// policy themselves.
func (a *OutputAssembler) AppendFunctionCall(callID, name, args string) {
	a.AppendFunctionCallWithNamespace(callID, name, "", args)
}

// AppendFunctionCallWithNamespace adds one function_call while retaining the
// declaration identity directly on the item. This avoids unsafe post-joins by
// call_id, which may be empty or repeated in upstream output.
func (a *OutputAssembler) AppendFunctionCallWithNamespace(callID, name, namespace, args string) {
	a.items = append(a.items, RespItem{
		Type: "function_call", CallID: callID, Name: name, Namespace: namespace, Arguments: FlexJSONString(args),
	})
}

// AppendCustomToolCall adds one native Responses freeform call.
func (a *OutputAssembler) AppendCustomToolCall(callID, name, input string) {
	a.AppendCustomToolCallWithNamespace(callID, name, "", input)
}

// AppendCustomToolCallWithNamespace is the custom-tool sibling of
// AppendFunctionCallWithNamespace.
func (a *OutputAssembler) AppendCustomToolCallWithNamespace(callID, name, namespace, input string) {
	a.items = append(a.items, RespItem{Type: "custom_tool_call", CallID: callID, Name: name, Namespace: namespace, Input: FlexJSONString(input), Status: "completed"})
}

// AppendReasoning adds one reasoning item in arrival order. Upstream
// thinking always precedes text and tool calls, so it lands first and the
// item positions keep matching the output_index values the stream announced.
func (a *OutputAssembler) AppendReasoning(item RespReasoningItem) {
	a.items = append(a.items, item)
}

// Render fills the reserved slot (or leads with the message for sites
// that never reserved but observed non-empty text) and returns the
// output array.
func (a *OutputAssembler) Render() []any {
	t := a.text.String()
	if t != "" || a.textSlot >= 0 {
		content, _ := json.Marshal([]outputTextPart{{Type: "output_text", Text: t, Annotations: []any{}, Logprobs: []any{}}})
		msg := RespItem{Type: "message", ID: a.messageID, Role: "assistant", Status: a.messageStatus, Content: content}
		if a.textSlot >= 0 {
			a.items[a.textSlot] = msg
		} else {
			rest := a.items
			a.items = make([]any, 0, len(rest)+1)
			a.items = append(a.items, msg)
			a.items = append(a.items, rest...)
		}
	}
	return a.items
}

// FunctionTool validates one tool definition for translation. toolType
// must be "function" — anything else is unsupported_protocol_or_parameter
// (FR-009: a non-function tool type is an unsupported parameter) naming
// the target endpoint. Callers normalize or preserve the parameter schema
// themselves from their own raw field.
func FunctionTool(toolType, targetLabel string) *errclass.Error {
	if toolType != "function" {
		return &errclass.Error{
			Class:   errclass.ClassUnsupported,
			Message: fmt.Sprintf("unsupported tool type %q; only function tools translate to %s", toolType, targetLabel),
		}
	}
	return nil
}
