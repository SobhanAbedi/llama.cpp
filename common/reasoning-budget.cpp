#include "reasoning-budget.h"
#include "common.h"
#include "unicode.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct token_matcher {
    std::vector<llama_token> tokens;
    size_t pos = 0;

    bool advance(llama_token token) {
        if (tokens.empty()) {
            return false;
        }

        if (token == tokens[pos]) {
            pos++;
            if (pos >= tokens.size()) {
                pos = 0;
                return true;
            }
        } else {
            pos = 0;
            if (token == tokens[0]) {
                pos = 1;
            }
        }
        return false;
    }

    void reset() { pos = 0; }
};

struct common_reasoning_hint_plan {
    int32_t point;
    int32_t target_percent;
    std::string tmpl;
};

struct common_reasoning_budget_ctx {
    const llama_vocab * vocab;

    token_matcher start_matcher;
    token_matcher end_matcher;
    std::vector<llama_token> forced_tokens;

    int32_t budget;           // maximum tokens in reasoning block
    int32_t remaining;        // tokens remaining in budget
    int32_t spent;            // tokens accepted in reasoning block

    common_reasoning_budget_state state;

    // for forcing
    size_t force_pos;         // next position in forced_tokens to force

    common_reasoning_hints hints;

    std::vector<common_reasoning_hint_plan> hint_plan;
    size_t hint_next = 0;
    size_t hint_index = 0;

    std::vector<llama_token> hint_tokens;
    std::string recent_text;
    int32_t wait_remaining = 0;
    bool prefilling = false;
    bool rearm = true;
};

static const char * common_reasoning_budget_name(const struct llama_sampler * /*smpl*/) {
    return "reasoning-budget";
}

static void replace_all(std::string & s, const std::string & search, const std::string & replace) {
    size_t pos = 0;
    while ((pos = s.find(search, pos)) != std::string::npos) {
        s.replace(pos, search.size(), replace);
        pos += replace.size();
    }
}

static bool string_ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string token_piece(const common_reasoning_budget_ctx * ctx, llama_token token) {
    if (ctx->vocab != nullptr) {
        return common_token_to_piece(ctx->vocab, token, false);
    }
    if (token >= 0 && token <= 255) {
        return std::string(1, (char) token);
    }
    return "";
}

static std::string render_hint(const common_reasoning_budget_ctx * ctx, const common_reasoning_hint_plan & hint) {
    std::string result = hint.tmpl;
    const int32_t percent = ctx->budget > 0 ? (int32_t) std::llround(100.0 * ctx->spent / ctx->budget) : 100;

    replace_all(result, "{{budget}}",           std::to_string(ctx->budget));
    replace_all(result, "{{spent}}",            std::to_string(ctx->spent));
    replace_all(result, "{{remaining}}",        std::to_string(std::max(0, ctx->remaining)));
    replace_all(result, "{{percent}}",          std::to_string(percent));
    replace_all(result, "{{target_spent}}",     std::to_string(hint.point));
    replace_all(result, "{{target_remaining}}", std::to_string(std::max<int32_t>(0, ctx->budget - hint.point)));
    replace_all(result, "{{target_percent}}",   std::to_string(hint.target_percent));
    replace_all(result, "{{hint_index}}",       std::to_string(ctx->hint_index + 1));
    replace_all(result, "{{hint_count}}",       std::to_string(ctx->hint_plan.size()));

    return result;
}

static std::vector<llama_token> tokenize_hint(const common_reasoning_budget_ctx * ctx, const std::string & text) {
    if (text.empty()) {
        return {};
    }
    if (ctx->vocab != nullptr) {
        return common_tokenize(ctx->vocab, text, false, true);
    }
    std::vector<llama_token> result;
    result.reserve(text.size());
    for (unsigned char ch : text) {
        result.push_back((llama_token) ch);
    }
    return result;
}

static void reset_hints(common_reasoning_budget_ctx * ctx) {
    ctx->hint_plan.clear();
    ctx->hint_next = 0;
    ctx->hint_index = 0;
    ctx->hint_tokens.clear();
    ctx->recent_text.clear();
    ctx->wait_remaining = 0;
}

static void plan_hints(common_reasoning_budget_ctx * ctx) {
    reset_hints(ctx);

    if (!ctx->hints.enabled || ctx->budget <= 0) {
        return;
    }

    std::map<int32_t, common_reasoning_hint_plan> points;

    auto add_log_point = [&](double fraction, const std::string & tmpl, bool overwrite) {
        if (fraction <= 0.0 || fraction >= 1.0 || tmpl.empty()) {
            return;
        }

        int32_t point = (int32_t) std::ceil(fraction * ctx->budget);
        point = std::max<int32_t>(1, std::min<int32_t>(ctx->budget, point));
        const int32_t target_percent = (int32_t) std::llround(100.0 * fraction);

        if (overwrite || points.find(point) == points.end()) {
            points[point] = { point, target_percent, tmpl };
        }
    };

    if (ctx->hints.log_intervals > 0) {
        const int32_t n_log = ctx->hints.log_intervals;
        const int32_t n_tail = (int32_t) ctx->hints.log_tail_templates.size();
        const int32_t tail_start = std::max<int32_t>(0, n_log - n_tail);

        for (int32_t idx = 0; idx < n_log; idx++) {
            const int32_t exponent = ctx->hints.log_first_point + idx;
            const double fraction = 1.0 - std::ldexp(1.0, -exponent);

            std::string tmpl;
            if (idx >= tail_start && idx - tail_start < n_tail) {
                tmpl = ctx->hints.log_tail_templates[idx - tail_start];
            } else {
                tmpl = ctx->hints.fixed_template;
            }

            add_log_point(fraction, tmpl, false);
        }
    }

    for (const auto & it : ctx->hints.log_templates) {
        add_log_point(it.first, it.second, true);
    }

    if (ctx->hints.frequency_multiplier > 0 && !ctx->hints.fixed_template.empty()) {
        const double fraction_first = 1.0 - std::ldexp(1.0, -ctx->hints.log_first_point);
        const double fraction_next  = 1.0 - std::ldexp(1.0, -(ctx->hints.log_first_point + 1));
        const int32_t point_first = (int32_t) std::ceil(fraction_first * ctx->budget);
        const int32_t point_next  = (int32_t) std::ceil(fraction_next  * ctx->budget);
        const int32_t step_log = point_next - point_first;

        int32_t multiplier = ctx->hints.frequency_multiplier;
        int32_t interval = multiplier > 0 ? (step_log + multiplier - 1) / multiplier : 0;
        while (multiplier > 1 && interval < ctx->hints.min_interval) {
            multiplier /= 2;
            interval = (step_log + multiplier - 1) / multiplier;
        }

        if (interval >= ctx->hints.min_interval && interval > 0) {
            for (int64_t point = interval; point < ctx->budget; point += interval) {
                points.emplace((int32_t) point, common_reasoning_hint_plan {
                    (int32_t) point,
                    (int32_t) std::llround(100.0 * point / ctx->budget),
                    ctx->hints.fixed_template,
                });
            }
        }
    }

    for (const auto & it : points) {
        ctx->hint_plan.push_back(it.second);
    }
}

static void skip_empty_hint_waits(common_reasoning_budget_ctx * ctx);

static bool maybe_start_hint(common_reasoning_budget_ctx * ctx) {
    if (!ctx->hints.enabled || ctx->hint_next >= ctx->hint_plan.size()) {
        return false;
    }

    const auto & hint = ctx->hint_plan[ctx->hint_next];
    if (ctx->spent < hint.point) {
        return false;
    }

    ctx->hint_index = ctx->hint_next;
    ctx->hint_next++;

    const std::string rendered = render_hint(ctx, hint);
    ctx->hint_tokens = tokenize_hint(ctx, rendered);
    if (ctx->hint_tokens.empty()) {
        return maybe_start_hint(ctx);
    }

    const int64_t min_remaining = (int64_t) ctx->hints.min_remaining_ratio * (int64_t) ctx->hint_tokens.size();
    if ((int64_t) ctx->remaining < min_remaining) {
        LOG_INF("reasoning-budget: skipped hint %zu, remaining=%d, hint_tokens=%zu, ratio=%d\n",
                ctx->hint_index + 1, ctx->remaining, ctx->hint_tokens.size(), ctx->hints.min_remaining_ratio);
        ctx->hint_tokens.clear();
        return maybe_start_hint(ctx);
    }

    ctx->state = REASONING_BUDGET_PENDING_HINT_PARAGRAPH;
    ctx->wait_remaining = ctx->hints.wait_paragraph;
    ctx->recent_text.clear();
    LOG_INF("reasoning-budget: hint %zu pending at spent=%d, remaining=%d\n",
            ctx->hint_index + 1, ctx->spent, ctx->remaining);
    skip_empty_hint_waits(ctx);
    return true;
}

static void force_hint(common_reasoning_budget_ctx * ctx) {
    ctx->state = REASONING_BUDGET_FORCING_HINT;
    ctx->force_pos = 0;
    ctx->end_matcher.reset();
    ctx->recent_text.clear();
    LOG_INF("reasoning-budget: forcing hint %zu (%zu tokens)\n", ctx->hint_index + 1, ctx->hint_tokens.size());
}

static void skip_empty_hint_waits(common_reasoning_budget_ctx * ctx) {
    bool again = true;
    while (again) {
        again = false;
        switch (ctx->state) {
            case REASONING_BUDGET_PENDING_HINT_PARAGRAPH:
                if (ctx->wait_remaining <= 0) {
                    ctx->state = REASONING_BUDGET_PENDING_HINT_NEWLINE;
                    ctx->wait_remaining = ctx->hints.wait_newline;
                    ctx->recent_text.clear();
                    again = true;
                }
                break;
            case REASONING_BUDGET_PENDING_HINT_NEWLINE:
                if (ctx->wait_remaining <= 0) {
                    ctx->state = REASONING_BUDGET_PENDING_HINT_SENTENCE;
                    ctx->wait_remaining = ctx->hints.wait_sentence;
                    ctx->recent_text.clear();
                    again = true;
                }
                break;
            case REASONING_BUDGET_PENDING_HINT_SENTENCE:
                if (ctx->wait_remaining <= 0) {
                    force_hint(ctx);
                }
                break;
            default:
                break;
        }
    }
}

static void advance_hint_wait(common_reasoning_budget_ctx * ctx, const std::string & piece) {
    ctx->recent_text += piece;
    if (ctx->recent_text.size() > 8) {
        ctx->recent_text.erase(0, ctx->recent_text.size() - 8);
    }

    switch (ctx->state) {
        case REASONING_BUDGET_PENDING_HINT_PARAGRAPH:
            if (string_ends_with(ctx->recent_text, "\n\n")) {
                force_hint(ctx);
                return;
            }
            ctx->wait_remaining--;
            if (ctx->wait_remaining <= 0) {
                ctx->state = REASONING_BUDGET_PENDING_HINT_NEWLINE;
                ctx->wait_remaining = ctx->hints.wait_newline;
                ctx->recent_text.clear();
                skip_empty_hint_waits(ctx);
            }
            break;
        case REASONING_BUDGET_PENDING_HINT_NEWLINE:
            if (string_ends_with(ctx->recent_text, "\n")) {
                force_hint(ctx);
                return;
            }
            ctx->wait_remaining--;
            if (ctx->wait_remaining <= 0) {
                ctx->state = REASONING_BUDGET_PENDING_HINT_SENTENCE;
                ctx->wait_remaining = ctx->hints.wait_sentence;
                ctx->recent_text.clear();
                skip_empty_hint_waits(ctx);
            }
            break;
        case REASONING_BUDGET_PENDING_HINT_SENTENCE:
            if (string_ends_with(ctx->recent_text, ". ")) {
                force_hint(ctx);
                return;
            }
            ctx->wait_remaining--;
            if (ctx->wait_remaining <= 0) {
                force_hint(ctx);
            }
            break;
        default:
            break;
    }
}

static bool is_pending_hint(common_reasoning_budget_state state) {
    return state == REASONING_BUDGET_PENDING_HINT_PARAGRAPH ||
           state == REASONING_BUDGET_PENDING_HINT_NEWLINE   ||
           state == REASONING_BUDGET_PENDING_HINT_SENTENCE;
}

static void force_end(common_reasoning_budget_ctx * ctx, const char * reason) {
    ctx->state = REASONING_BUDGET_FORCING;
    ctx->force_pos = 0;
    ctx->end_matcher.reset();
    ctx->hint_tokens.clear();
    ctx->recent_text.clear();
    LOG_INF("reasoning-budget: %s, forcing end sequence\n", reason);
}

static void common_reasoning_budget_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    switch (ctx->state) {
        case REASONING_BUDGET_IDLE:
        {
            if (ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                ctx->spent = 0;
                if (!ctx->prefilling) {
                    plan_hints(ctx);
                }
                LOG_INF("reasoning-budget: activated, budget=%d tokens\n", ctx->budget);

                if (!ctx->prefilling && ctx->remaining <= 0) {
                    force_end(ctx, "budget=0");
                }
            }
            break;
        }
        case REASONING_BUDGET_COUNTING:
        case REASONING_BUDGET_PENDING_HINT_PARAGRAPH:
        case REASONING_BUDGET_PENDING_HINT_NEWLINE:
        case REASONING_BUDGET_PENDING_HINT_SENTENCE:
        case REASONING_BUDGET_WAITING_UTF8:
        {
            if (ctx->end_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_DONE;
                reset_hints(ctx);
                LOG_INF("reasoning-budget: deactivated (natural end)\n");
                break;
            }

            bool utf8_complete = true;
            if (ctx->vocab != nullptr) {
                utf8_complete = common_utf8_is_complete(token_piece(ctx, token));
            }

            if (ctx->state == REASONING_BUDGET_WAITING_UTF8) {
                if (utf8_complete) {
                    force_end(ctx, "UTF-8 complete");
                }
            } else {
                ctx->remaining--;
                ctx->spent++;
                if (ctx->prefilling) {
                    break;
                } else if (ctx->remaining <= 0) {
                    if (utf8_complete) {
                        force_end(ctx, "budget exhausted");
                    } else {
                        ctx->state = REASONING_BUDGET_WAITING_UTF8;
                        ctx->end_matcher.reset();
                        LOG_INF("reasoning-budget: budget exhausted, waiting for UTF-8 completion\n");
                    }
                } else if (is_pending_hint(ctx->state)) {
                    advance_hint_wait(ctx, token_piece(ctx, token));
                } else {
                    maybe_start_hint(ctx);
                }
            }
            break;
        }
        case REASONING_BUDGET_FORCING_HINT:
            ctx->force_pos++;
            ctx->remaining--;
            ctx->spent++;
            if (ctx->force_pos >= ctx->hint_tokens.size()) {
                ctx->hint_tokens.clear();
                if (ctx->remaining <= 0) {
                    force_end(ctx, "budget exhausted after hint");
                } else {
                    ctx->state = REASONING_BUDGET_COUNTING;
                    maybe_start_hint(ctx);
                    LOG_INF("reasoning-budget: forced hint complete\n");
                }
            }
            break;
        case REASONING_BUDGET_FORCING:
            ctx->force_pos++;
            if (ctx->force_pos >= ctx->forced_tokens.size()) {
                ctx->state = REASONING_BUDGET_DONE;
                reset_hints(ctx);
                LOG_INF("reasoning-budget: forced sequence complete, done\n");
            }
            break;
        case REASONING_BUDGET_DONE:
            // Re-arm on a new start tag: some models emit multiple <think> blocks
            // per response, and each should get a fresh budget window.
            if (ctx->rearm && ctx->start_matcher.advance(token)) {
                ctx->state = REASONING_BUDGET_COUNTING;
                ctx->remaining = ctx->budget;
                ctx->spent = 0;
                ctx->end_matcher.reset();
                if (!ctx->prefilling) {
                    plan_hints(ctx);
                }
                LOG_INF("reasoning-budget: re-activated on new start tag, budget=%d tokens\n", ctx->budget);

                if (!ctx->prefilling && ctx->remaining <= 0) {
                    force_end(ctx, "budget=0");
                }
            }
            break;
    }
}

static void common_reasoning_budget_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    if (ctx->state != REASONING_BUDGET_FORCING && ctx->state != REASONING_BUDGET_FORCING_HINT) {
        // passthrough - don't modify logits
        return;
    }

    const auto & forced_tokens = ctx->state == REASONING_BUDGET_FORCING_HINT ? ctx->hint_tokens : ctx->forced_tokens;

    if (ctx->force_pos >= forced_tokens.size()) {
        return;
    }

    const llama_token forced = forced_tokens[ctx->force_pos];

    // set all logits to -inf except the forced token
    for (size_t i = 0; i < cur_p->size; i++) {
        if (cur_p->data[i].id != forced) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

static void common_reasoning_budget_reset(struct llama_sampler * smpl) {
    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;
    ctx->state = REASONING_BUDGET_IDLE;
    ctx->remaining = ctx->budget;
    ctx->spent = 0;
    ctx->start_matcher.reset();
    ctx->end_matcher.reset();
    ctx->force_pos = 0;
    ctx->prefilling = false;
    ctx->rearm = true;
    reset_hints(ctx);
}

static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab * vocab, const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens, const std::vector<llama_token> & forced_tokens,
        int32_t budget, common_reasoning_budget_state initial_state, const common_reasoning_hints & hints);

static struct llama_sampler * common_reasoning_budget_clone(const struct llama_sampler * smpl);

static void common_reasoning_budget_free(struct llama_sampler * smpl) {
    delete (common_reasoning_budget_ctx *) smpl->ctx;
}

static struct llama_sampler_i common_reasoning_budget_i = {
    /* .name              = */ common_reasoning_budget_name,
    /* .accept            = */ common_reasoning_budget_accept,
    /* .apply             = */ common_reasoning_budget_apply,
    /* .reset             = */ common_reasoning_budget_reset,
    /* .clone             = */ common_reasoning_budget_clone,
    /* .free              = */ common_reasoning_budget_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler * common_reasoning_budget_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const common_reasoning_budget_ctx *) smpl->ctx;

    return llama_sampler_init(
        /* .iface = */ &common_reasoning_budget_i,
        /* .ctx   = */ new common_reasoning_budget_ctx(*ctx)
    );
}

static struct llama_sampler * common_reasoning_budget_init_state(
        const struct llama_vocab             * vocab,
        const std::vector<llama_token>       & start_tokens,
        const std::vector<llama_token>       & end_tokens,
        const std::vector<llama_token>       & forced_tokens,
        int32_t                                budget,
        common_reasoning_budget_state          initial_state,
        const common_reasoning_hints         & hints) {
    // promote COUNTING with budget <= 0 to FORCING
    if (initial_state == REASONING_BUDGET_COUNTING && budget <= 0) {
        initial_state = REASONING_BUDGET_FORCING;
    }

    return llama_sampler_init(
        /* .iface = */ &common_reasoning_budget_i,
        /* .ctx   = */ new common_reasoning_budget_ctx {
            /* .vocab         = */ vocab,
            /* .start_matcher = */ { start_tokens, 0 },
            /* .end_matcher   = */ { end_tokens, 0 },
            /* .forced_tokens = */ forced_tokens,
            /* .budget        = */ budget,
            /* .remaining     = */ budget,
            /* .spent         = */ 0,
            /* .state         = */ initial_state,
            /* .force_pos     = */ 0,
            /* .hints         = */ hints,
            /* .hint_plan     = */ {},
            /* .hint_next     = */ 0,
            /* .hint_index    = */ 0,
            /* .hint_tokens   = */ {},
            /* .recent_text   = */ "",
            /* .wait_remaining = */ 0,
            /* .prefilling    = */ false,
            /* .rearm         = */ true,
        }
    );
}

struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state) {
    return common_reasoning_budget_init_state(vocab, start_tokens, end_tokens, forced_tokens, budget, initial_state, {});
}

struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab       * vocab,
        const std::vector<llama_token> & start_tokens,
        const std::vector<llama_token> & end_tokens,
        const std::vector<llama_token> & forced_tokens,
        int32_t                          budget,
        common_reasoning_budget_state    initial_state,
        const common_reasoning_hints    & hints) {
    return common_reasoning_budget_init_state(vocab, start_tokens, end_tokens, forced_tokens, budget, initial_state, hints);
}

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl) {
    if (!smpl) {
        return REASONING_BUDGET_IDLE;
    }
    return ((const common_reasoning_budget_ctx *)smpl->ctx)->state;
}

void common_reasoning_budget_prefill(
        struct llama_sampler           * smpl,
        const std::vector<llama_token> & tokens) {
    if (!smpl) {
        return;
    }

    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;
    ctx->prefilling = true;
    for (llama_token token : tokens) {
        llama_sampler_accept(smpl, token);
    }
    ctx->prefilling = false;

    if (ctx->state == REASONING_BUDGET_COUNTING) {
        plan_hints(ctx);
        while (ctx->hint_next < ctx->hint_plan.size() && ctx->hint_plan[ctx->hint_next].point <= ctx->spent) {
            ctx->hint_next++;
        }

        if (ctx->remaining <= 0) {
            force_end(ctx, "budget exhausted by prefill");
        }
    }
}

bool common_reasoning_budget_force(struct llama_sampler * smpl) {
    if (!smpl) {
        return false;
    }

    auto * ctx = (common_reasoning_budget_ctx *) smpl->ctx;

    // only a sampler that is actively reasoning may be forced;
    // any other state (idle, already forcing the end, waiting, or done) is left untouched
    if (ctx->state != REASONING_BUDGET_COUNTING &&
        ctx->state != REASONING_BUDGET_PENDING_HINT_PARAGRAPH &&
        ctx->state != REASONING_BUDGET_PENDING_HINT_NEWLINE &&
        ctx->state != REASONING_BUDGET_PENDING_HINT_SENTENCE &&
        ctx->state != REASONING_BUDGET_FORCING_HINT) {
        return false;
    }

    ctx->rearm = false;
    force_end(ctx, "manual transition");
    LOG_INF("reasoning-budget: forced into forcing state (manual transition)\n");

    return true;
}
