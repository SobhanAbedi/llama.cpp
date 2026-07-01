#include "reasoning-budget.h"
#include "unicode.h"

#include "llama.h"
#include "ggml.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

// Reasoning budget sampler test helper
// These tests use nullptr vocab which safely falls back to treating all tokens as complete
// (The UTF-8 boundary detection logic is tested separately in test_utf8_boundary_detection)
static void test_reasoning_budget(
    const char * test_name,
    const std::vector<llama_token> & sequence,
    const std::vector<llama_token> & start_tokens,
    const std::vector<llama_token> & end_tokens,
    const std::vector<llama_token> & forced_tokens,
    int32_t budget,
    common_reasoning_budget_state initial_state,
    size_t expected_force_start,   // token index where forcing should start (SIZE_MAX = never)
    size_t expected_force_end      // token index where forcing should end (after this, no more forcing)
) {
    // Find the maximum token ID to ensure our vocab covers all tokens
    llama_token max_token = 0;
    for (auto t : sequence) max_token = std::max(max_token, t);
    for (auto t : start_tokens) max_token = std::max(max_token, t);
    for (auto t : end_tokens) max_token = std::max(max_token, t);
    for (auto t : forced_tokens) max_token = std::max(max_token, t);

    // Create a minimal sampler with mock vocabulary
    // For this test, we use nullptr as vocab since we're testing state transitions
    // The UTF-8 boundary check will treat all tokens as complete (safe fallback)
    auto * sampler = common_reasoning_budget_init(
        nullptr,  // vocab - not used for basic state machine tests
        start_tokens,
        end_tokens,
        forced_tokens,
        budget,
        initial_state
    );

    // Create a test token data array for checking forcing behavior
    // Vocab size must be large enough to include all tokens (start, end, forced, sequence)
    std::vector<llama_token_data> cur;
    const size_t n_vocab = (size_t)max_token + 1;
    for (size_t i = 0; i < n_vocab; i++) {
        cur.emplace_back(llama_token_data{(llama_token)i, logf((float)(i+1)), 0.0f});
    }
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };

    size_t actual_force_start = SIZE_MAX;
    size_t actual_force_end = SIZE_MAX;

    // Feed the sequence and track when forcing occurs
    for (size_t i = 0; i < sequence.size(); i++) {
        // Check if we're in forcing state by applying and seeing if logits are modified
        cur_p.selected = -1;
        for (size_t j = 0; j < cur.size(); j++) {
            cur[j].logit = logf((float)(j+1));  // reset logits
        }

        llama_sampler_apply(sampler, &cur_p);

        // Check if forcing is active (all logits except one should be -INFINITY)
        size_t finite_count = 0;
        llama_token finite_token = -1;
        for (size_t j = 0; j < cur.size(); j++) {
            if (std::isfinite(cur[j].logit)) {
                finite_count++;
                finite_token = cur[j].id;
            }
        }

        llama_sampler_accept(sampler, sequence[i]);

        fprintf(stderr, "    i=%zu: token=%d, finite_count=%zu, finite_token=%d\n", i, (int)sequence[i], finite_count, (int)finite_token);

        if (finite_count == 1) {
            if (actual_force_start == SIZE_MAX) {
                actual_force_start = i;
            }
            actual_force_end = i;
        } else if (actual_force_start != SIZE_MAX && actual_force_end != SIZE_MAX) {
            // Forcing stopped
            break;
        }
    }

    llama_sampler_free(sampler);

    // Verify forcing occurred at expected positions
    if (expected_force_start == SIZE_MAX) {
        if (actual_force_start != SIZE_MAX) {
            fprintf(stderr, "Test '%s' FAILED: Expected no forcing, but forcing occurred at %zu\n", test_name, actual_force_start);
            GGML_ASSERT(false && "Expected no forcing, but forcing occurred");
        }
    } else {
        if (actual_force_start == SIZE_MAX) {
            fprintf(stderr, "Test '%s' FAILED: Expected forcing but none occurred\n", test_name);
            GGML_ASSERT(false && "Expected forcing but none occurred");
        }
        if (actual_force_start != expected_force_start) {
            fprintf(stderr, "Test '%s' FAILED: Forcing started at %zu, expected %zu\n", test_name, actual_force_start, expected_force_start);
            GGML_ASSERT(false && "Forcing started at wrong position");
        }
    }

    if (expected_force_end != SIZE_MAX) {
        if (actual_force_end < expected_force_end) {
            fprintf(stderr, "Test '%s' FAILED: Forcing ended at %zu, expected >= %zu\n", test_name, actual_force_end, expected_force_end);
            GGML_ASSERT(false && "Forcing ended too early");
        }
    }

    fprintf(stderr, "  Test '%s' passed (force_start=%zu, force_end=%zu)\n", test_name, actual_force_start, actual_force_end);
    (void)sequence;
}

static llama_token get_forced_token(struct llama_sampler * sampler, llama_token max_token) {
    std::vector<llama_token_data> cur;
    const size_t n_vocab = (size_t) max_token + 1;
    for (size_t i = 0; i < n_vocab; i++) {
        cur.emplace_back(llama_token_data{(llama_token) i, logf((float) (i + 1)), 0.0f});
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);

    size_t finite_count = 0;
    llama_token finite_token = LLAMA_TOKEN_NULL;
    for (size_t i = 0; i < cur.size(); i++) {
        if (std::isfinite(cur[i].logit)) {
            finite_count++;
            finite_token = cur[i].id;
        }
    }

    GGML_ASSERT(finite_count == 1 && "sampler is not forcing exactly one token");
    return finite_token;
}

static bool sampler_is_forcing(struct llama_sampler * sampler, llama_token max_token, llama_token & forced_token) {
    std::vector<llama_token_data> cur;
    const size_t n_vocab = (size_t) max_token + 1;
    for (size_t i = 0; i < n_vocab; i++) {
        cur.emplace_back(llama_token_data{(llama_token) i, logf((float) (i + 1)), 0.0f});
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);

    size_t finite_count = 0;
    forced_token = LLAMA_TOKEN_NULL;
    for (size_t i = 0; i < cur.size(); i++) {
        if (std::isfinite(cur[i].logit)) {
            finite_count++;
            forced_token = cur[i].id;
        }
    }

    return finite_count == 1;
}

static std::vector<llama_token> run_reasoning_sequence(
        struct llama_sampler * sampler,
        const std::vector<llama_token> & sequence,
        llama_token max_token) {
    std::vector<llama_token> forced;

    for (llama_token token : sequence) {
        llama_token forced_token;
        if (sampler_is_forcing(sampler, max_token, forced_token)) {
            forced.push_back(forced_token);
            llama_sampler_accept(sampler, forced_token);
        } else {
            llama_sampler_accept(sampler, token);
        }
    }

    return forced;
}

static common_reasoning_hints make_hints() {
    common_reasoning_hints hints;
    hints.enabled = true;
    hints.wait_paragraph = 0;
    hints.wait_newline = 0;
    hints.wait_sentence = 0;
    hints.min_remaining_ratio = 0;
    return hints;
}

static std::string collect_hint_tokens(const std::vector<llama_token> & tokens) {
    std::string result;
    for (llama_token token : tokens) {
        if (token == 'P' || token == 'L') {
            result.push_back((char) token);
        }
    }
    return result;
}

static void test_reasoning_hints_combined_schedule() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    {
        auto hints = make_hints();
        hints.frequency_multiplier = 1;
        hints.min_interval = 3;
        hints.fixed_template = "P";
        hints.log_intervals = 5;
        hints.log_tail_templates = { "L", "L", "L", "L", "L" };

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 32, REASONING_BUDGET_IDLE, hints);
        std::vector<llama_token> sequence(64, 'x');
        sequence.insert(sequence.begin(), 300);
        const auto forced_out = run_reasoning_sequence(sampler, sequence, 400);

        GGML_ASSERT(collect_hint_tokens(forced_out) == "PLLLLL");
        llama_sampler_free(sampler);
    }

    {
        auto hints = make_hints();
        hints.frequency_multiplier = 4;
        hints.min_interval = 3;
        hints.fixed_template = "P";
        hints.log_intervals = 5;
        hints.log_tail_templates = { "L", "L", "L", "L", "L" };

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 32, REASONING_BUDGET_IDLE, hints);
        std::vector<llama_token> sequence(64, 'x');
        sequence.insert(sequence.begin(), 300);
        const auto forced_out = run_reasoning_sequence(sampler, sequence, 400);

        GGML_ASSERT(collect_hint_tokens(forced_out) == "PPPLPLLLL");
        llama_sampler_free(sampler);
    }

    fprintf(stderr, "  Test 'reasoning hints combined schedule' passed\n");
}

static void test_reasoning_hints_log_first_point() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto hints = make_hints();
    hints.frequency_multiplier = 1;
    hints.min_interval = 3;
    hints.fixed_template = "P";
    hints.log_intervals = 4;
    hints.log_first_point = 2;
    hints.log_tail_templates = { "L", "L", "L", "L" };

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 32, REASONING_BUDGET_IDLE, hints);
    std::vector<llama_token> sequence(64, 'x');
    sequence.insert(sequence.begin(), 300);
    const auto forced_out = run_reasoning_sequence(sampler, sequence, 400);

    GGML_ASSERT(collect_hint_tokens(forced_out) == "PPPPPLLLL");
    llama_sampler_free(sampler);
    fprintf(stderr, "  Test 'reasoning hints log first point' passed\n");
}

static void test_reasoning_hints_generated_log_tail_templates() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto hints = make_hints();
    hints.frequency_multiplier = 1;
    hints.fixed_template = "F";
    hints.log_intervals = 3;
    hints.log_tail_templates = { "A", "B" };

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 16, REASONING_BUDGET_IDLE, hints);
    const auto forced_out = run_reasoning_sequence(sampler, {
        300,
        'x', 'x', 'x', 'x',
        'x', 'x', 'x', 'x',
        'x', 'x', 'x', 'x',
        'x', 'x', 'x', 'x',
        'x', 'x', 'x', 'x'
    }, 400);

    GGML_ASSERT(forced_out.size() >= 4);
    GGML_ASSERT(forced_out[0] == 'F'); // periodic point before the first log point
    GGML_ASSERT(forced_out[1] == 'F'); // first generated log point uses fixed-template fallback
    GGML_ASSERT(forced_out[2] == 'A'); // custom tail template, assigned from the end
    GGML_ASSERT(forced_out[3] == 'B'); // final custom tail template

    llama_sampler_free(sampler);
    fprintf(stderr, "  Test 'reasoning hints generated log tail templates' passed\n");
}

static void test_reasoning_hints_budget_adaptation() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto hints = make_hints();
    hints.fixed_template = "H";
    hints.log_intervals = 1;

    auto * sampler_16 = common_reasoning_budget_init(nullptr, start, end, forced, 16, REASONING_BUDGET_IDLE, hints);
    const auto forced_16 = run_reasoning_sequence(sampler_16, {300, 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x'}, 400);
    GGML_ASSERT(!forced_16.empty() && forced_16[0] == 'H');
    llama_sampler_free(sampler_16);

    auto * sampler_32 = common_reasoning_budget_init(nullptr, start, end, forced, 32, REASONING_BUDGET_IDLE, hints);
    const auto forced_32 = run_reasoning_sequence(sampler_32, {300, 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x'}, 400);
    GGML_ASSERT(forced_32.empty());
    llama_sampler_free(sampler_32);

    fprintf(stderr, "  Test 'reasoning hints budget adaptation' passed\n");
}

static void test_reasoning_hints_boundaries() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    {
        auto hints = make_hints();
        hints.log_templates[0.1] = "P";
        hints.wait_paragraph = 3;
        hints.wait_newline = 0;
        hints.wait_sentence = 0;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
        const auto forced_out = run_reasoning_sequence(sampler, {300, 'a', 'a', 'x', '\n', '\n', 'z'}, 400);
        GGML_ASSERT(!forced_out.empty() && forced_out[0] == 'P');
        llama_sampler_free(sampler);
    }

    {
        auto hints = make_hints();
        hints.log_templates[0.1] = "N";
        hints.wait_paragraph = 1;
        hints.wait_newline = 3;
        hints.wait_sentence = 0;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
        const auto forced_out = run_reasoning_sequence(sampler, {300, 'a', 'a', 'x', '\n', 'z'}, 400);
        GGML_ASSERT(!forced_out.empty() && forced_out[0] == 'N');
        llama_sampler_free(sampler);
    }

    {
        auto hints = make_hints();
        hints.log_templates[0.1] = "S";
        hints.wait_paragraph = 1;
        hints.wait_newline = 1;
        hints.wait_sentence = 3;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
        const auto forced_out = run_reasoning_sequence(sampler, {300, 'a', 'a', 'x', 'y', '.', ' ', 'z'}, 400);
        GGML_ASSERT(!forced_out.empty() && forced_out[0] == 'S');
        llama_sampler_free(sampler);
    }

    {
        auto hints = make_hints();
        hints.log_templates[0.1] = "I";
        hints.wait_paragraph = 1;
        hints.wait_newline = 1;
        hints.wait_sentence = 1;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
        const auto forced_out = run_reasoning_sequence(sampler, {300, 'a', 'a', 'x', 'y', 'z', 'w'}, 400);
        GGML_ASSERT(!forced_out.empty() && forced_out[0] == 'I');
        llama_sampler_free(sampler);
    }

    fprintf(stderr, "  Test 'reasoning hints boundaries' passed\n");
}

static void test_reasoning_hints_skip_and_manual_force() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    {
        auto hints = make_hints();
        hints.log_templates[0.2] = "long";
        hints.min_remaining_ratio = 20;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 10, REASONING_BUDGET_IDLE, hints);
        const auto forced_out = run_reasoning_sequence(sampler, {300, 'a', 'a', 'b', 'b', 'c'}, 400);
        GGML_ASSERT(forced_out.empty());
        llama_sampler_free(sampler);
    }

    {
        auto hints = make_hints();
        hints.log_templates[0.1] = "H";
        hints.wait_paragraph = 10;

        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
        llama_sampler_accept(sampler, 300);
        llama_sampler_accept(sampler, 'a');
        llama_sampler_accept(sampler, 'a');
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_PENDING_HINT_PARAGRAPH);
        GGML_ASSERT(common_reasoning_budget_force(sampler));
        GGML_ASSERT(get_forced_token(sampler, 400) == 302);
        llama_sampler_free(sampler);
    }

    fprintf(stderr, "  Test 'reasoning hints skip and manual force' passed\n");
}

static void test_reasoning_hints_prefill() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto hints = make_hints();
    hints.log_templates[0.25] = "A";
    hints.log_templates[0.5] = "B";

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
    common_reasoning_budget_prefill(sampler, {300, 'x', 'x', 'x', 'x', 'x', 'x'});

    llama_token forced_token;
    GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_COUNTING);
    GGML_ASSERT(!sampler_is_forcing(sampler, 400, forced_token));

    const auto forced_out = run_reasoning_sequence(sampler, {'x', 'x', 'x', 'x', 'x', 'x'}, 400);
    GGML_ASSERT(forced_out.size() == 1);
    GGML_ASSERT(forced_out[0] == 'B');

    llama_sampler_free(sampler);
    fprintf(stderr, "  Test 'reasoning hints prefill' passed\n");
}

static void test_reasoning_budget_manual_force_is_terminal() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE);
    llama_sampler_accept(sampler, 300);
    llama_sampler_accept(sampler, 'x');
    GGML_ASSERT(common_reasoning_budget_force(sampler));

    llama_sampler_accept(sampler, 302);
    llama_sampler_accept(sampler, 301);
    GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

    llama_sampler_accept(sampler, 300);
    GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

    llama_sampler_free(sampler);
    fprintf(stderr, "  Test 'reasoning budget manual force is terminal' passed\n");
}

static void test_reasoning_hints_clone_pending() {
    const std::vector<llama_token> start = {300};
    const std::vector<llama_token> end = {301};
    const std::vector<llama_token> forced = {302, 301};

    auto hints = make_hints();
    hints.log_templates[0.1] = "C";
    hints.wait_paragraph = 3;

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 20, REASONING_BUDGET_IDLE, hints);
    llama_sampler_accept(sampler, 300);
    llama_sampler_accept(sampler, 'a');
    llama_sampler_accept(sampler, 'a');
    GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_PENDING_HINT_PARAGRAPH);

    auto * clone = llama_sampler_clone(sampler);
    const auto forced_out = run_reasoning_sequence(clone, {'\n', '\n', 'z'}, 400);
    GGML_ASSERT(!forced_out.empty() && forced_out[0] == 'C');

    llama_sampler_free(clone);
    llama_sampler_free(sampler);
    fprintf(stderr, "  Test 'reasoning hints clone pending' passed\n");
}

static void test_reasoning_budget_clone_mid_counting() {
    const std::vector<llama_token> start = {100};
    const std::vector<llama_token> end = {101};
    const std::vector<llama_token> forced = {102, 101};

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 2, REASONING_BUDGET_IDLE);

    llama_sampler_accept(sampler, 100); // COUNTING, remaining=2
    llama_sampler_accept(sampler, 50);  // COUNTING, remaining=1

    auto * clone = llama_sampler_clone(sampler);
    llama_sampler_accept(clone, 51); // should exhaust the cloned remaining budget

    GGML_ASSERT(get_forced_token(clone, 102) == 102 && "cloned counting state lost remaining budget");

    llama_sampler_free(clone);
    llama_sampler_free(sampler);
}

static void test_reasoning_budget_clone_mid_forcing() {
    const std::vector<llama_token> start = {100};
    const std::vector<llama_token> end = {101};
    const std::vector<llama_token> forced = {102, 101};

    auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 0, REASONING_BUDGET_FORCING);

    GGML_ASSERT(get_forced_token(sampler, 102) == 102);
    llama_sampler_accept(sampler, 102); // advance to the second forced token

    auto * clone = llama_sampler_clone(sampler);

    GGML_ASSERT(get_forced_token(clone, 102) == 101 && "cloned forcing state lost force position");

    llama_sampler_free(clone);
    llama_sampler_free(sampler);
}

static void test_reasoning_budget_force_manual() {
    const std::vector<llama_token> start  = {100};
    const std::vector<llama_token> end    = {101};
    const std::vector<llama_token> forced = {102, 101};

    // if COUNTING, force() succeeds and begins forcing the end sequence from the start
    {
        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 5, REASONING_BUDGET_IDLE);

        llama_sampler_accept(sampler, 100); // COUNTING, remaining=5
        llama_sampler_accept(sampler, 50);  // COUNTING, remaining=4
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_COUNTING);

        GGML_ASSERT(common_reasoning_budget_force(sampler) && "force() should succeed from COUNTING");
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);

        // forces the configured sequence from force_pos=0, then transitions to DONE
        GGML_ASSERT(get_forced_token(sampler, 102) == 102);
        llama_sampler_accept(sampler, 102);
        GGML_ASSERT(get_forced_token(sampler, 102) == 101);
        llama_sampler_accept(sampler, 101);
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

        llama_sampler_free(sampler);
    }

    // if IDLE, force() is a no-op
    {
        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 5, REASONING_BUDGET_IDLE);

        GGML_ASSERT(!common_reasoning_budget_force(sampler) && "force() must not transition from IDLE");
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_IDLE);

        llama_sampler_free(sampler);
    }

    // if DONE, force() is a no-op
    {
        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 5, REASONING_BUDGET_IDLE);

        llama_sampler_accept(sampler, 100); // COUNTING
        llama_sampler_accept(sampler, 101); // natural end -> DONE
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

        GGML_ASSERT(!common_reasoning_budget_force(sampler) && "force() must not transition from DONE");
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

        llama_sampler_free(sampler);
    }

    // if FORCING, force() is a no-op and must not rewind the force position
    {
        auto * sampler = common_reasoning_budget_init(nullptr, start, end, forced, 0, REASONING_BUDGET_FORCING);

        GGML_ASSERT(get_forced_token(sampler, 102) == 102);
        llama_sampler_accept(sampler, 102); // advance to the second forced token (force_pos=1)

        GGML_ASSERT(!common_reasoning_budget_force(sampler) && "force() must not transition from FORCING");
        GGML_ASSERT(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
        GGML_ASSERT(get_forced_token(sampler, 102) == 101 && "force() must not rewind the force position");

        llama_sampler_free(sampler);
    }

    // a null sampler is safely ignored
    GGML_ASSERT(!common_reasoning_budget_force(nullptr));

    fprintf(stderr, "  Test 'manual force transition' passed\n");
}

// UTF-8 boundary detection unit test
// Tests common_utf8_is_complete() from reasoning-budget.h
static void test_utf8_boundary_detection() {
    // Complete sequences
    GGML_ASSERT(common_utf8_is_complete("hello"));
    GGML_ASSERT(common_utf8_is_complete(""));
    GGML_ASSERT(common_utf8_is_complete("\xC2\xA0"));            // complete 2-byte UTF-8 (U+00A0)
    GGML_ASSERT(common_utf8_is_complete("\xE2\x80\x9C"));        // complete 3-byte UTF-8 (left double quote)
    GGML_ASSERT(common_utf8_is_complete("\xF0\x9F\x98\x80"));    // complete 4-byte UTF-8 (emoji)
    GGML_ASSERT(common_utf8_is_complete("abc\xC3\xA9"));         // ASCII + complete 2-byte

    // Incomplete sequences
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xC2", 1)));            // 2-byte start, missing continuation
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xE2\x80", 2)));        // 3-byte start + 1 cont, missing 1
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xE2", 1)));            // 3-byte start, missing 2
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xF0\x9F\x98", 3)));    // 4-byte start + 2 cont, missing 1
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xF0\x9F", 2)));        // 4-byte start + 1 cont, missing 2
    GGML_ASSERT(!common_utf8_is_complete(std::string("\xF0", 1)));            // 4-byte start, missing 3
    GGML_ASSERT(!common_utf8_is_complete(std::string("\x80", 1)));            // orphan continuation byte

    // Mixed: ASCII followed by start of multi-byte
    GGML_ASSERT(!common_utf8_is_complete(std::string("hello\xC3", 6)));       // ASCII + incomplete 2-byte
    GGML_ASSERT(common_utf8_is_complete(std::string("hello\xC3\xA9", 7)));    // ASCII + complete 2-byte
}

int main(void) {
    // Reasoning budget sampler tests
    printf("Testing reasoning budget sampler... ");

    // Test 1: Basic budget with start/end tokens - no forcing (natural end before budget exhausted)
    {
        const std::vector<llama_token> start = {100};  // start token
        const std::vector<llama_token> end = {101};    // end token
        const std::vector<llama_token> forced = {102}; // forced token (not used in this test)
        const std::vector<llama_token> sequence = {100, 50, 51, 101, 52}; // start, two tokens, end, one more

        test_reasoning_budget("natural end before budget exhausted", sequence, start, end, forced,
            5,      // budget of 5 tokens
            REASONING_BUDGET_IDLE,
            SIZE_MAX, SIZE_MAX); // no forcing expected (natural end)
    }

    // Test 2: Budget exhausted, forcing should occur
    // Flow: i=0 apply()->passthrough, accept(100)->COUNTING; i=1 accept(50)->remaining=1
    // i=2 accept(51)->remaining=0->FORCING; i=3 apply() forces token[0]; i=4 apply() forces token[1]
    // At i=4, accept() advances force_pos to 2 which equals forced_tokens.size(), so state becomes DONE
    {
        const std::vector<llama_token> start = {100};
        const std::vector<llama_token> end = {101};
        const std::vector<llama_token> forced = {102, 101}; // forced message + end
        const std::vector<llama_token> sequence = {100, 50, 51, 52, 53}; // start + 4 tokens (budget=2)

        test_reasoning_budget("budget exhausted forcing", sequence, start, end, forced,
            2,      // budget of 2 tokens
            REASONING_BUDGET_IDLE,
            3,      // forcing starts at i=3 (accept at i=2 depletes budget, apply at i=3 forces)
            4);     // forcing continues through i=4 (accept at i=4 transitions to DONE)
    }

    // Test 3: Activate immediately with budget=0, forcing should start right away
    // Flow: init promotes COUNTING+budget=0 to FORCING, so apply() sees FORCING at i=0
    {
        const std::vector<llama_token> start = {100};
        const std::vector<llama_token> end = {101};
        const std::vector<llama_token> forced = {102, 101};
        const std::vector<llama_token> sequence = {100, 50, 51, 52}; // start token first, then 3 tokens

        test_reasoning_budget("activate immediately budget=0", sequence, start, end, forced,
            0,      // budget of 0 tokens
            REASONING_BUDGET_COUNTING, // starts counting, promoted to FORCING since budget=0
            0,      // forcing starts at i=0 (initialized in FORCING, apply forces immediately)
            1);     // forcing continues through i=1 (accept at i=1 transitions to DONE)
    }

    // Test 4: No start/end tokens configured - passthrough (no forcing)
    {
        const std::vector<llama_token> start = {};
        const std::vector<llama_token> end = {};
        const std::vector<llama_token> forced = {102};
        const std::vector<llama_token> sequence = {50, 51, 52, 53};

        test_reasoning_budget("no start/end configured", sequence, start, end, forced,
            2,      // budget
            REASONING_BUDGET_IDLE,
            SIZE_MAX, SIZE_MAX); // no forcing (no start/end configured)
    }

    // Test 5: Activate immediately with budget > 0, count down then force
    // Flow: i=0 accept(50)->remaining=1, i=1 accept(51)->remaining=0->FORCING
    // Forcing starts at i=2 (apply sees FORCING after accept at i=1 transitioned)
    {
        const std::vector<llama_token> start = {100};
        const std::vector<llama_token> end = {101};
        const std::vector<llama_token> forced = {102, 101};
        const std::vector<llama_token> sequence = {50, 51, 52, 53};

        test_reasoning_budget("activate immediately with budget", sequence, start, end, forced,
            2,      // budget of 2 tokens
            REASONING_BUDGET_COUNTING,
            2,      // forcing starts at i=2 (after 2 accepts deplete budget, apply at i=2 forces)
            3);     // forcing continues through i=3
    }

    // Test 6: Multi-block thinking. First block ends naturally at i=2, second
    // start tag at i=3 re-arms the budget, which then exhausts at i=5.
    // Regression: before this fix, DONE absorbed all subsequent tokens and a
    // second <think> block ran unbudgeted.
    // Flow: i=0 accept(100)->COUNTING rem=2; i=1 accept(50)->rem=1;
    //       i=2 accept(101)->end_matcher matches, DONE;
    //       i=3 accept(100)->re-arm, COUNTING rem=2;
    //       i=4 accept(60)->rem=1; i=5 accept(61)->rem=0->FORCING;
    //       i=6 apply()->forces token[0]=102, accept(62)->force_pos=1, stay FORCING;
    //       i=7 apply()->forces token[1]=101, accept(63)->force_pos=2->DONE.
    {
        const std::vector<llama_token> start = {100};
        const std::vector<llama_token> end = {101};
        const std::vector<llama_token> forced = {102, 101};
        const std::vector<llama_token> sequence = {100, 50, 101, 100, 60, 61, 62, 63};

        test_reasoning_budget("multi-block re-arms budget after DONE", sequence, start, end, forced,
            2,      // budget of 2 tokens (per block)
            REASONING_BUDGET_IDLE,
            6,      // forcing starts at i=6 (after second block exhausts at i=5)
            7);     // forcing continues through i=7
    }

    test_reasoning_budget_clone_mid_counting();
    test_reasoning_budget_clone_mid_forcing();
    test_reasoning_budget_force_manual();
    test_reasoning_hints_combined_schedule();
    test_reasoning_hints_log_first_point();
    test_reasoning_hints_generated_log_tail_templates();
    test_reasoning_hints_budget_adaptation();
    test_reasoning_hints_boundaries();
    test_reasoning_hints_skip_and_manual_force();
    test_reasoning_hints_prefill();
    test_reasoning_budget_manual_force_is_terminal();
    test_reasoning_hints_clone_pending();

    printf("OK (17 tests passed)\n");

    printf("Testing UTF-8 boundary detection... ");
    test_utf8_boundary_detection();
    printf("OK\n");

    return 0;
}
