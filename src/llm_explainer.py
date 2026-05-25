"""OpenRouter-powered LLM remediation planning for drift results."""

from __future__ import annotations

import json
import os
from json import JSONDecodeError
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


OPENROUTER_BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL_DEFAULT = "z-ai/glm-4.5-air:free"
LLM_REMEDIATION_PATH = Path("reports/llm_remediation.json")
MAX_TOKENS = 1024
DEFAULT_MAX_RETRIES = 3
LAST_N_BATCHES = 10

SYSTEM_PROMPT = """You are a senior MLOps engineer and statistician.
You are reviewing a model monitoring report.
You will receive a drift summary for a production ML model that predicts bank customer churn.
Your job is to produce a structured, actionable remediation plan.

The model uses these 11 features: credit_score, age, tenure, balance, products_number,
estimated_salary, credit_card, active_member, gender_encoded, country_Germany, country_Spain.

For context:
- KS test detects distributional shift in continuous features.
  A p-value below 0.05 means the production distribution differs from reference.
- PSI measures population stability for categorical and ordinal features.
  PSI < 0.10 is stable. PSI 0.10-0.20 is a warning. PSI > 0.20 requires action.

Respond ONLY with a valid JSON object. No preamble. No markdown fences.
The JSON must have exactly these keys:
{
  "severity": "low" | "moderate" | "high" | "critical",
  "root_cause_hypothesis": "string",
  "business_impact": "string",
  "immediate_actions": ["action1", "action2"],
  "retraining_recommendation": "string",
  "monitoring_adjustments": ["adjustment1"],
  "estimated_model_degradation": "string"
}"""


def get_model_name() -> str:
    """Return the configured OpenRouter model name.

    Returns:
        Model name from environment or the project default.
    """
    return os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL_DEFAULT)


def get_openai_client() -> OpenAI:
    """Create an OpenAI client configured for OpenRouter.

    Returns:
        Configured OpenAI client.

    Raises:
        EnvironmentError: If `OPENROUTER_API_KEY` is not configured.
    """
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not configured. See .env.example."
        )
    base_url = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL_DEFAULT)
    return OpenAI(api_key=api_key, base_url=base_url)


def build_drift_summary(drift_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate batch-level drift results into a compact LLM summary.

    Args:
        drift_results: List of detector result dictionaries.

    Returns:
        Compact drift summary for prompt construction.
    """
    n_batches = len(drift_results)
    drifted_batches = [result for result in drift_results if result["drift_detected"]]
    first_drift_batch = drifted_batches[0]["batch_number"] if drifted_batches else None
    per_feature_worst_ks: dict[str, float] = {}
    per_feature_worst_psi: dict[str, float] = {}

    for result in drift_results:
        for feature, feature_result in result["ks_results"].items():
            p_value = float(feature_result["p_value"])
            current = per_feature_worst_ks.get(feature, 1.0)
            per_feature_worst_ks[feature] = min(current, p_value)
        for feature, feature_result in result["psi_results"].items():
            psi_value = float(feature_result["psi"])
            current = per_feature_worst_psi.get(feature, 0.0)
            per_feature_worst_psi[feature] = max(current, psi_value)

    first_window = drift_results[:LAST_N_BATCHES]
    last_window = drift_results[-LAST_N_BATCHES:] if drift_results else []
    first_count = sum(len(result["drifted_features"]) for result in first_window)
    last_count = sum(len(result["drifted_features"]) for result in last_window)

    return {
        "n_batches": n_batches,
        "n_drifted": len(drifted_batches),
        "first_drift_batch": first_drift_batch,
        "per_feature_worst_ks": per_feature_worst_ks,
        "per_feature_worst_psi": per_feature_worst_psi,
        "drift_acceleration": bool(last_count > first_count),
        "first_window_drift_feature_count": int(first_count),
        "last_window_drift_feature_count": int(last_count),
    }


def build_user_prompt(drift_summary: dict[str, Any]) -> str:
    """Build the user-facing prompt from the compact drift summary.

    Args:
        drift_summary: Aggregated drift results across all batches.

    Returns:
        Formatted string prompt for the LLM.
    """
    ks_lines = [
        f"- {feature}: worst p-value {value:.6f}"
        for feature, value in drift_summary["per_feature_worst_ks"].items()
    ]
    psi_lines = [
        f"- {feature}: worst PSI {value:.6f}"
        for feature, value in drift_summary["per_feature_worst_psi"].items()
    ]
    return "\n".join(
        [
            "Drift was injected gradually starting batch 10 to simulate realistic degradation.",
            f"Total batches analyzed: {drift_summary['n_batches']}",
            f"Number of drifted batches: {drift_summary['n_drifted']}",
            f"First drift batch: {drift_summary['first_drift_batch']}",
            f"Drift accelerating: {drift_summary['drift_acceleration']}",
            "Worst KS p-values by feature:",
            *ks_lines,
            "Worst PSI values by feature:",
            *psi_lines,
            "Produce the remediation JSON now.",
        ]
    )


def _strip_json_fences(raw_content: str) -> str:
    """Strip markdown JSON fences from a model response.

    Args:
        raw_content: Raw LLM response text.

    Returns:
        Response content with surrounding markdown fences removed.
    """
    cleaned = raw_content.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned.removeprefix("```json").strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```").strip()
    if cleaned.endswith("```"):
        cleaned = cleaned.removesuffix("```").strip()
    return cleaned


def call_llm(
    client: OpenAI,
    user_prompt: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Call the OpenRouter chat completion endpoint and parse JSON output.

    Args:
        client: Configured OpenAI client.
        user_prompt: Compact user prompt.
        max_retries: Maximum JSON parsing retry attempts.

    Returns:
        Parsed remediation dictionary, or a fallback error dictionary.
    """
    last_response = ""
    model_name = get_model_name()
    for _attempt in range(max_retries):
        response = client.chat.completions.create(
            model=model_name,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            extra_headers={
                "HTTP-Referer": "https://github.com/drift-monitor",
                "X-Title": "Drift Monitor",
            },
        )
        last_response = response.choices[0].message.content or ""
        try:
            return json.loads(_strip_json_fences(last_response))
        except JSONDecodeError:
            continue
    return {"error": "LLM returned unparseable response", "raw": last_response}


def build_missing_key_response() -> dict[str, Any]:
    """Build the placeholder remediation response for missing API keys.

    Returns:
        Placeholder remediation dictionary.
    """
    return {
        "severity": "unknown",
        "root_cause_hypothesis": (
            "API key not configured - set OPENROUTER_API_KEY in .env."
        ),
        "business_impact": "LLM analysis was skipped because no API key is configured.",
        "immediate_actions": ["Set OPENROUTER_API_KEY in .env or rerun with --skip-llm."],
        "retraining_recommendation": (
            "Configure LLM explainer to get AI-powered analysis."
        ),
        "monitoring_adjustments": ["Continue reviewing drift_log.json directly."],
        "estimated_model_degradation": "Unknown until LLM remediation is configured.",
    }


def save_remediation(result: dict[str, Any], drift_summary: dict[str, Any]) -> None:
    """Save the LLM remediation payload.

    Args:
        result: LLM or placeholder remediation response.
        drift_summary: Compact drift summary sent to the model.

    Returns:
        None.
    """
    LLM_REMEDIATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "drift_summary": drift_summary,
        "llm_response": result,
        "model_used": get_model_name(),
    }
    LLM_REMEDIATION_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
        newline="\n",
    )


def main(drift_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build drift summary, call the LLM, and save the remediation plan.

    Args:
        drift_results: List of detector result dictionaries.

    Returns:
        LLM remediation response dictionary.
    """
    drift_summary = build_drift_summary(drift_results)
    user_prompt = build_user_prompt(drift_summary)
    try:
        client = get_openai_client()
        result = call_llm(client, user_prompt)
    except EnvironmentError as exc:
        print(f"Warning: {exc}")
        result = build_missing_key_response()
    save_remediation(result, drift_summary)
    print(f"LLM remediation plan saved to {LLM_REMEDIATION_PATH}")
    return result
