#pragma once

#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

enum common_reasoning_budget_state {
    REASONING_BUDGET_IDLE,         // waiting for start sequence
    REASONING_BUDGET_COUNTING,     // counting down tokens
    REASONING_BUDGET_PENDING_HINT_PARAGRAPH,
    REASONING_BUDGET_PENDING_HINT_NEWLINE,
    REASONING_BUDGET_PENDING_HINT_SENTENCE,
    REASONING_BUDGET_FORCING_HINT,
    REASONING_BUDGET_FORCING,      // forcing budget message + end sequence
    REASONING_BUDGET_WAITING_UTF8, // budget exhausted, waiting for UTF-8 completion
    REASONING_BUDGET_DONE,         // passthrough forever
};

struct common_reasoning_hints {
    bool enabled = false;

    int32_t frequency_multiplier = 0;
    int32_t min_interval = 0;
    std::string fixed_template;
    int32_t log_intervals = 0;
    int32_t log_first_point = 1;
    std::vector<std::string> log_tail_templates;
    std::map<double, std::string> log_templates;

    int32_t wait_paragraph = -1;
    int32_t wait_newline   = -1;
    int32_t wait_sentence  = -1;

    int32_t min_remaining_ratio = 20;
};

// Creates a reasoning budget sampler that limits token generation inside a
// reasoning block (e.g. between <think> and </think>).
//
// State machine: IDLE -> COUNTING -> WAITING_UTF8 -> FORCING -> DONE
//   IDLE:         passthrough, watching for start_tokens sequence
//   COUNTING:     counting down remaining tokens, watching for natural end_tokens
//   WAITING_UTF8: budget exhausted, allowing tokens to complete a UTF-8 sequence
//   FORCING:      forces forced_tokens token-by-token (all other logits -> -inf)
//   DONE:         passthrough forever
//
// Parameters:
//   vocab          - vocabulary (used for UTF-8 boundary detection; can be nullptr)
//   start_tokens   - token sequence that activates counting
//   end_tokens     - token sequence for natural deactivation
//   forced_tokens  - token sequence forced when budget expires
//   budget         - max tokens allowed in the reasoning block
//   initial_state  - initial state
//
struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state = REASONING_BUDGET_IDLE);

struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state,
        const common_reasoning_hints    & hints);

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl);

// Restore sampler state from an assistant generation prompt without injecting
// hints for checkpoints that are already part of the prefill.
void common_reasoning_budget_prefill(
        struct llama_sampler           * smpl,
        const std::vector<llama_token> & tokens);

// Manually transition the reasoning budget sampler into the FORCING state.
// Returns true if the transition occurred.
bool common_reasoning_budget_force(struct llama_sampler * smpl);
