# `customer_still_unhappy` Standalone Sub-Prompts

Total exported conversations: **483** (all `llm_called=true` conversations in `bad_price_yesterday`, `bad_price_competitor`, `out_of_stock_general`, `out_of_stock_one_item`).

## Files
- `conversations_483.jsonl`: One JSON object per line with `convo_id`, current verdict, `true_branch` / `false_branch` expectations, `clean_transcript`, and a ready-to-paste `prompt`.
- `batches/batch_01.txt` .. `batch_25.txt`: Ready-to-paste batches of 20 conversations each for Google AI Studio or any LLM web UI.

## Expected Output Schema
```json
{
  "convo_id": 8032,
  "customer_still_unhappy": true,
  "reason": "Customer still asked for yesterday's price."
}
```

## What Should Happen (`true` vs `false`)
- `bad_price_yesterday` & `bad_price_competitor`:
  - `true` -> branch `customer_still_unhappy_promo` (`promo-code` required)
  - `false` -> branch `customer_convinced` (`promo-code` forbidden)
- `out_of_stock_general`:
  - `true` -> branch `customer_still_unhappy_promo` (`promo-code` required)
  - `false` -> branch `customer_satisfied` (`promo-code` forbidden)
- `out_of_stock_one_item`:
  - `true` -> branch `customer_unhappy_backorder` (`make-purchase` required)
  - `false` -> branch `customer_satisfied` (`make-purchase` forbidden)
