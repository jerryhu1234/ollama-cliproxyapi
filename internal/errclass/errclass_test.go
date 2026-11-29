package errclass

import (
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
)

func TestClassConstants(t *testing.T) {
	want := map[Class]string{
		ClassAuth:         "auth_failure",
		ClassInvalidModel: "invalid_model",
		ClassUnsupported:  "unsupported_protocol_or_parameter",
		ClassRateLimit:    "rate_limit",
		ClassQuota:        "quota_exhaustion",
		ClassBilling:      "billing",
		ClassUpstream:     "upstream_server_failure",
		ClassNetwork:      "timeout_or_network_failure",
		ClassTranslation:  "translation_failure",
	}
	for cls, s := range want {
		if string(cls) != s {
			t.Errorf("Class(%q) constant = %q, want %q", s, string(cls), s)
		}
	}
}

func TestErrorMessage(t *testing.T) {
	e := &Error{Class: ClassRateLimit, Message: "slow down", StatusCode: 429}
	if got := e.Error(); got != "rate_limit: slow down" {
		t.Errorf("Error() = %q", got)
	}
}

// TestUsageLimit429IsAccountLevelQuota pins the ollama.com monthly-cap shape:
// "you (user) have reached your monthly usage limit, add ..." arrives as a
// bare 429 with no Retry-After header (the real sample carries only a trace
// id). It is account-level exhaustion, not a per-model rate limit, so it must
// upgrade to ClassQuota AND mark CredentialScoped — that pair routes the host
// to credential_quota instead of the generic 1s→30min exponential ladder.
func TestUsageLimit429IsAccountLevelQuota(t *testing.T) {
	e := FromStatus(429, `you (averyllin) have reached your monthly usage limit, add credits or upgrade your plan`)
	if e.Class != ClassQuota || !e.CredentialScoped || !e.Retryable || e.StatusCode != 429 {
		t.Fatalf("usage-limit 429 = %+v", e)
	}
	// Weekly-cap variant from a second live sample ("you (lunadpe) have
	// reached your weekly usage limit, upgrade...") — same bare-429 shape,
	// same substring predicate.
	weekly := FromStatus(429, `you (lunadpe) have reached your weekly usage limit, upgrade your plan`)
	if weekly.Class != ClassQuota || !weekly.CredentialScoped || weekly.StatusCode != 429 {
		t.Fatalf("weekly usage-limit 429 = %+v", weekly)
	}
	// Ollama Pro 5-hour session window (account-side: the balance API's
	// Session window the predictor already consumes). No live 429 sample
	// yet — these two pin the preemptive vocabulary and must be replaced
	// with the real message once one is captured.
	session := FromStatus(429, `you have reached the limit of your 5-hour session window`)
	if session.Class != ClassQuota || !session.CredentialScoped {
		t.Fatalf("session-window 429 = %+v", session)
	}
	sessionLimit := FromStatus(429, `session limit reached for this account`)
	if sessionLimit.Class != ClassQuota || !sessionLimit.CredentialScoped {
		t.Fatalf("session-limit 429 = %+v", sessionLimit)
	}
	// A plain rate-limit 429 must NOT be credential-scoped: it keeps the
	// host's fast-recovery ladder semantics.
	plain := FromStatus(429, `{"error":{"message":"rate limit exceeded, slow down"}}`)
	if plain.Class != ClassRateLimit || plain.CredentialScoped {
		t.Fatalf("plain 429 = %+v", plain)
	}
	// The "quota" wording path keeps its upgrade and gains the scope too.
	quota := FromStatus(429, "quota exceeded for project")
	if quota.Class != ClassQuota || !quota.CredentialScoped {
		t.Fatalf("quota 429 = %+v", quota)
	}
	// 402 keeps its billing class and is NOT credential-flagged: the host's
	// 402 branch is already a fixed credential-wide 30-minute cooldown, and
	// credential_quota routing is documented for 429 only.
	billing := FromStatus(402, "monthly usage limit reached")
	if billing.Class != ClassQuota || billing.CredentialScoped {
		t.Fatalf("402 usage-limit = %+v", billing)
	}
}

func TestFromStatus(t *testing.T) {
	tests := []struct {
		name      string
		status    int
		message   string
		class     Class
		retryable bool
	}{
		{"401 auth failure", 401, "bad key", ClassAuth, true},
		{"401 quota text stays auth", 401, "quota exhausted for key", ClassAuth, true},
		{"403 forbidden auth failure", 403, "no access", ClassAuth, true},
		{"402 billing failure", 402, "payment required", ClassBilling, true},
		{"404 invalid model", 404, "no such model", ClassInvalidModel, false},
		{"429 rate limit", 429, "too many", ClassRateLimit, true},
		{"429 quota text upgrades", 429, "quota exceeded for project", ClassQuota, true},
		{"429 Go usage limit", 429, "GoUsageLimitError", ClassRateLimit, true},
		{"403 quota text upgrades", 403, "quota exhausted", ClassQuota, true},
		{"402 quota text bills as quota", 402, "quota depleted", ClassQuota, true},
		{"408 client timeout unsupported", 408, "request timeout", ClassUnsupported, false},
		{"502 upstream", 502, "bad gateway", ClassUpstream, true},
		{"500 upstream", 500, "boom", ClassUpstream, true},
		{"599 upstream", 599, "weird", ClassUpstream, true},
		{"400 unsupported", 400, "bad field", ClassUnsupported, false},
		{"418 unsupported", 418, "teapot", ClassUnsupported, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := FromStatus(tc.status, tc.message)
			if got.Class != tc.class || got.Retryable != tc.retryable ||
				got.StatusCode != tc.status || got.Message != tc.message {
				t.Errorf("FromStatus(%d,%q) = %+v", tc.status, tc.message, got)
			}
		})
	}
}

// TestCloudflareChallengeClassification pins the WAF-interstitial rule at the
// errclass level: Cloudflare fronts ollama.com, so a challenge arrives as an
// ordinary 403 whose markers ("Just a moment...", "challenge-platform")
// usually sit deep in the HTML. Callers that never go through
// shared.UpstreamStatusError (adapter stream-error paths) must classify it the
// same way — ClassUpstream + retryable + the host's "cloudflare challenge"
// phrase — while a plain 403 keeps auth treatment.
func TestCloudflareChallengeClassification(t *testing.T) {
	challenge := `<!DOCTYPE html><html><head><meta charset="UTF-8">` +
		`<meta http-equiv="X-UA-Compatible" content="IE=edge"><title>Just a moment...</title>` +
		`<script src="/cdn-cgi/challenge-platform/h/b/orchestrate/chl_page/v1"></script>` +
		`</head><body><div id="cf-wrapper">Attention Required!</div></body></html>`
	if !IsCloudflareChallengeText(challenge) {
		t.Fatal("IsCloudflareChallengeText missed a real challenge page")
	}
	e := FromStatus(403, challenge)
	if e.Class != ClassUpstream || !e.Retryable || e.StatusCode != 403 {
		t.Fatalf("classification = %+v", e)
	}
	if !strings.HasPrefix(e.Message, "cloudflare challenge: ") {
		t.Fatalf("message = %q", e.Message)
	}
	// A message that already carries the phrase is not prefixed twice.
	if got := FromStatus(403, "cloudflare challenge: just a moment").Message; strings.Count(got, "cloudflare challenge") != 1 {
		t.Fatalf("double prefix: %q", got)
	}
	// The upgrade is 403-only.
	if got := FromStatus(429, challenge); strings.Contains(got.Message, "cloudflare challenge") {
		t.Fatalf("429 gained the challenge phrase: %q", got.Message)
	}
	// "attention required" alone is NOT enough — a plain credential-403 whose
	// message happens to carry the phrase must keep auth treatment (the host
	// requires co-occurrence too); the phrase is the standard challenge-page
	// title only in the presence of Cloudflare's own branding.
	attentionOnly := `<!DOCTYPE html><html><head><title>Attention Required!</title></head></html>`
	if IsCloudflareChallengeText(attentionOnly) {
		t.Fatal("attention-required alone must not classify as a challenge")
	}
	if got := FromStatus(403, attentionOnly); got.Class != ClassAuth {
		t.Fatalf("attention-only 403 class = %q, want auth", got.Class)
	}
	for _, plain := range []string{`{"error":"forbidden"}`, "", "<html><body>403 Forbidden</body></html>"} {
		if IsCloudflareChallengeText(plain) {
			t.Fatalf("false positive on %q", plain)
		}
		if got := FromStatus(403, plain); got.Class != ClassAuth {
			t.Fatalf("%q: class = %q, want auth", plain, got.Class)
		}
	}
}

func TestFromNetwork(t *testing.T) {
	e := FromNetwork(errors.New("dial tcp: refused"))
	if e.Class != ClassNetwork || !e.Retryable || e.StatusCode != http.StatusBadGateway ||
		e.Message != "dial tcp: refused" {
		t.Errorf("FromNetwork(err) = %+v", e)
	}
	nilErr := FromNetwork(nil)
	if nilErr.Message != "" || !nilErr.Retryable {
		t.Errorf("FromNetwork(nil) = %+v", nilErr)
	}
}

func TestTranslation(t *testing.T) {
	e := Translation("cannot map tool calls")
	if e.Class != ClassTranslation || e.Retryable || e.StatusCode != http.StatusBadRequest {
		t.Errorf("Translation() = %+v", e)
	}
}

// TestZeroStatusConstructorsCarryHostVisibleHTTPStatus pins the constructors
// for request-side and network-side failures to real HTTP statuses: the host
// maps HTTPStatus 0 to 500 and then either cools/rotates the credential or
// reports a generic server error, for what is actually a malformed client
// request (400) or an upstream transport failure (502).
func TestZeroStatusConstructorsCarryHostVisibleHTTPStatus(t *testing.T) {
	if got := Translation("untranslatable body").StatusCode; got != http.StatusBadRequest {
		t.Errorf("Translation status = %d, want 400", got)
	}
	if got := UpstreamFallback("stream broke").StatusCode; got != http.StatusBadGateway {
		t.Errorf("UpstreamFallback status = %d, want 502", got)
	}
	if got := FromNetwork(errors.New("dial tcp: refused")).StatusCode; got != http.StatusBadGateway {
		t.Errorf("FromNetwork status = %d, want 502", got)
	}
}

func TestUpstreamFallback(t *testing.T) {
	e := UpstreamFallback("upstream stream broke: Bearer sk-secret99 mid-chunk")
	if e.Class != ClassUpstream {
		t.Errorf("Class = %q, want %q", e.Class, ClassUpstream)
	}
	if !e.Retryable {
		t.Error("Retryable = false, want true (§7: upstream server failures are retryable)")
	}
	if e.StatusCode != http.StatusBadGateway {
		t.Errorf("StatusCode = %+v", e)
	}
	want := "upstream stream broke: Bearer [redacted] mid-chunk"
	if e.Message != want {
		t.Errorf("Message = %q, want redacted %q", e.Message, want)
	}
}

func TestPostFirstByteNetwork(t *testing.T) {
	e := PostFirstByteNetwork("stream read after first byte: Bearer sk-secret99 dropped")
	if e.Class != ClassNetwork {
		t.Errorf("Class = %q, want %q", e.Class, ClassNetwork)
	}
	if e.Retryable {
		t.Error("Retryable = true, want false (§7: post-first-byte failures must never retry)")
	}
	if e.StatusCode != 0 {
		t.Errorf("StatusCode = %+v", e)
	}
	want := "stream read after first byte: Bearer [redacted] dropped"
	if e.Message != want {
		t.Errorf("Message = %q, want redacted %q", e.Message, want)
	}
}

func TestToEnvelopeError(t *testing.T) {
	in := &Error{Class: ClassAuth, Message: "Bearer sk-secret failed", StatusCode: 401}
	got := ToEnvelopeError(in)
	want := pluginabi.Error{Code: "auth_failure", Message: "Bearer [redacted] failed", Retryable: false, HTTPStatus: 401}
	if got != want {
		t.Errorf("ToEnvelopeError = %+v, want %+v", got, want)
	}
}

// TestToEnvelopeErrorUpstreamCode pins the code promotion: a safe provider
// code extracted from the upstream JSON error body (or stamped by the
// context-overflow / billing-remap kernels) replaces the class as the
// envelope Code; with no code, the class code rides alone. The v8 routing
// fields must survive the promotion untouched.
func TestToEnvelopeErrorUpstreamCode(t *testing.T) {
	got := ToEnvelopeError(&Error{
		Class:        ClassQuota,
		UpstreamCode: "insufficient_credits",
		Message:      "You have insufficient credits",
		StatusCode:   http.StatusPaymentRequired,
		Retryable:    true,
	})
	if got.Code != "insufficient_credits" {
		t.Errorf("Code = %q, want the upstream code", got.Code)
	}
	if got.HTTPStatus != http.StatusPaymentRequired || !got.Retryable {
		t.Errorf("routing fields lost: %+v", got)
	}
	empty := ToEnvelopeError(&Error{Class: ClassAuth, Message: "denied", StatusCode: 401})
	if empty.Code != string(ClassAuth) {
		t.Errorf("Code = %q, want the class code when no upstream code is set", empty.Code)
	}
}

// TestToEnvelopeErrorPropagatesRetryAndScope pins the v8 routing fields: the
// conductor times cooldowns from RetryAfterSeconds and reads CredentialScoped
// to widen a 429 from the model to the whole credential.
func TestToEnvelopeErrorPropagatesRetryAndScope(t *testing.T) {
	got := ToEnvelopeError(&Error{
		Class:             ClassRateLimit,
		Message:           "slow down",
		StatusCode:        http.StatusTooManyRequests,
		Retryable:         true,
		RetryAfterSeconds: 30,
		CredentialScoped:  true,
	})
	if got.RetryAfterSeconds != 30 {
		t.Errorf("RetryAfterSeconds = %d, want 30", got.RetryAfterSeconds)
	}
	if !got.CredentialScoped || !got.IsCredentialScoped() {
		t.Errorf("CredentialScoped not propagated: %+v", got)
	}
	if got.ErrorCode() != "rate_limit" || got.StatusCode() != http.StatusTooManyRequests {
		t.Errorf("v8 routing fields = %+v", got)
	}
}

func TestRedact(t *testing.T) {
	tests := []struct{ in, want string }{
		{"plain failure", "plain failure"},
		{"Authorization: Bearer abc123 bad", "Authorization: Bearer [redacted] bad"},
		{"bearer lower-case tok!", "Bearer [redacted] tok!"},
		{"two: Bearer a1 and Bearer b2 end", "two: Bearer [redacted] and Bearer [redacted] end"},
		{"trailing token Bearer z9", "trailing token Bearer [redacted]"},
		{"list Bearer t1,x \"Bearer t2\"", "list Bearer [redacted],x \"Bearer [redacted]\""},
		{"lone word bearer", "lone word Bearer [redacted]"},
		{"tabbed\tBearer\ttok\tend", "tabbed\tBearer [redacted]\tend"},
	}
	for _, tc := range tests {
		if got := Redact(tc.in); got != tc.want {
			t.Errorf("Redact(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestRedactAPIKeyEchoes(t *testing.T) {
	tests := []struct{ in, want string }{
		// Header echo forms: colon, JSON quotes, equals, bare space.
		{"upstream said x-api-key: sk-ant-api03-9f2Kx7QwLp end", "upstream said x-api-key: [redacted] end"},
		{`{"error":{"message":"invalid x-api-key sk-live-ab12cd34ef"}}`, `{"error":{"message":"invalid x-api-key [redacted]"}}`},
		{"auth failed x-api-key=AKIA1234ABCD5678 retry", "auth failed x-api-key=[redacted] retry"},
		{"echo X-API-Key sk-test-1234567890 done", "echo X-API-Key [redacted] done"},
		// Base64 alphabet (+, /, =) values are covered by the value class.
		{"echo x-api-key: aGVsbG8rd29ybGQ9 end", "echo x-api-key: [redacted] end"},
		{"auth x-api-key=Ab12Cd34+/EFghIjKl== retry", "auth x-api-key=[redacted] retry"},
		// Prose after the header name must not be mangled.
		{"missing x-api-key authentication header", "missing x-api-key authentication header"},
		{"the x-api-key header is required", "the x-api-key header is required"},
		{"x-api-key: request rejected by policy", "x-api-key: request rejected by policy"},
		// Too short to be a key.
		{"x-api-key: abc123 next", "x-api-key: abc123 next"},
		// Bearer behavior unchanged alongside the new pattern.
		{"Bearer tok1 then x-api-key: sk-99887766aabb end", "Bearer [redacted] then x-api-key: [redacted] end"},
	}
	for _, tc := range tests {
		got := Redact(tc.in)
		if got != tc.want {
			t.Errorf("Redact(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if again := Redact(got); again != got {
			t.Errorf("Redact not idempotent on %q: %q", got, again)
		}
	}
}

func TestRedactBareAPIKeyEchoes(t *testing.T) {
	tests := []struct{ in, want string }{
		{"upstream said api-key: sk-ant-api03-9f2Kx7QwLp end", "upstream said api-key: [redacted] end"},
		{"auth failed api-key=AWS4wJalrz12345678 retry", "auth failed api-key=[redacted] retry"},
		{`{"error":{"message":"invalid api_key sk-live-ab12cd34ef"}}`, `{"error":{"message":"invalid api_key [redacted]"}}`},
		{"echo API-Key zy98xw76vu54 done", "echo API-Key [redacted] done"},
		// x-api-key behavior is unchanged and not mangled into x-[redacted].
		{"upstream said x-api-key: sk-ant-api03-9f2Kx7QwLp end", "upstream said x-api-key: [redacted] end"},
		// Prose after the bare name must not be mangled; too-short values stay.
		{"missing api-key authentication header", "missing api-key authentication header"},
		{"api-key: request rejected by policy", "api-key: request rejected by policy"},
		{"api-key: abc123 next", "api-key: abc123 next"},
		// Related words with no key value must pass through untouched.
		{"api keys are rotated weekly", "api keys are rotated weekly"},
	}
	for _, tc := range tests {
		got := Redact(tc.in)
		if got != tc.want {
			t.Errorf("Redact(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if again := Redact(got); again != got {
			t.Errorf("Redact not idempotent on %q: %q", got, again)
		}
	}
}

func TestRedactQueryKeys(t *testing.T) {
	tests := []struct{ in, want string }{
		// Transport-failure URL echo with a query-carried key.
		{`Get "https://gw.example/v1?api_key=SECRET9key": dial tcp 1.2.3.4:443`, `Get "https://gw.example/v1?api_key=[redacted]": dial tcp 1.2.3.4:443`},
		// Parameter name kept (all alias spellings), value redacted.
		{"bad url ?key=v9alue trailing", "bad url ?key=[redacted] trailing"},
		{"fail ?access_token=abc123def456 end", "fail ?access_token=[redacted] end"},
		{"hyphen url ?api-key=zzz999yyy888 done", "hyphen url ?api-key=[redacted] done"},
		// Consecutive params survive; only keyed values redacted.
		{"https://gw.example/v1?api_key=S3cret&model=gpt&token=tok999 still here",
			"https://gw.example/v1?api_key=[redacted]&model=gpt&token=[redacted] still here"},
		// Unrelated params untouched.
		{"https://gw.example/v1?page=2&q=quota+limit", "https://gw.example/v1?page=2&q=quota+limit"},
	}
	for _, tc := range tests {
		got := Redact(tc.in)
		if got != tc.want {
			t.Errorf("Redact(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if again := Redact(got); again != got {
			t.Errorf("Redact not idempotent on %q: %q", got, again)
		}
	}
}
