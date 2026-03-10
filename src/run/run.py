import warnings
warnings.filterwarnings("ignore")

import json
import os
from typing import Dict, Any, List

import pandas as pd
from dotenv import load_dotenv
from openai import AzureOpenAI


def main():
    # ----------------------------
    # 1) Load environment
    # ----------------------------
    envfilepath = str(input("\nEnter the path to your env file: ").strip()) or ".env"
    _ = load_dotenv(envfilepath)

    openai_api_key = os.getenv("API_KEY")
    openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    azure_openai_endpoint = os.getenv("AZURE_ENDPOINT")
    gpt_model_deployment_name = os.getenv("GPT_DEPLOYMENT_NAME", "gpt-4o")

    if not openai_api_key or not openai_api_version or not azure_openai_endpoint:
        raise ValueError(
            "Missing Azure OpenAI environment variables. "
            "Please check API_KEY, AZURE_OPENAI_API_VERSION, and AZURE_ENDPOINT."
        )

    client = AzureOpenAI(
        api_version=openai_api_version,
        azure_endpoint=azure_openai_endpoint,
        api_key=openai_api_key,
    )

    def gpt_oneshot(prompt_sys: str, prompt_usr: str, temperature: float = 0.0) -> str:
        prompt_sys = prompt_sys.replace("\n", " ")
        prompt_usr = prompt_usr.replace("\n", " ")

        response = client.chat.completions.create(
            model=gpt_model_deployment_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": prompt_sys},
                {"role": "user", "content": prompt_usr},
            ],
        )
        return response.choices[0].message.content

    # ----------------------------
    # 2) Example use cases
    # ----------------------------
    use_cases = [
        "I want to develop a digital assistant for my customer (travel agency) that will assist travel agents in finding the cheapest price for travelers. The customer would like that the assistant is built only using OpenAI models with a SLO response time <5 sec. Also, we would like the solution to be as cost effective as possible.",
        "I want to develop a digital assistant for my customer (hotel chain) that will assist travelers by recommending activities to do at their destination. I would like that my assistant use open-source models and have the best performance in reasoning. No need for a fast solution as long as it is accurate and can handle multiple concurrent calls.",
        "I need an internal customer-support copilot for airline operations. It must support English and French, have strong tool-calling ability, moderate cost, and low hallucination risk. Latency matters but accuracy matters more.",
        "I want a multilingual chatbot for e-commerce customer support. It should support Arabic, French, and English, be low cost, and offer acceptable response speed. Open-source models are preferred but not mandatory.",
    ]

    print("\nAvailable Use Cases:")
    for i, uc in enumerate(use_cases):
        print(f"[{i}] {uc}")

    usecase = str(input("\nEnter the use case description, choose one above or enter a new one: ")).strip()
    use_case_description = usecase
    print(f"\nSelected use case:\n{use_case_description}\n")

    # ----------------------------
    # 3) Prompt for structured extraction
    # ----------------------------
    extraction_prompt = """
    You are an expert metadata-extraction and model-selection agent.
    Given a free-form LLM use case description, extract and return exactly the following JSON.
    If a value cannot be determined, use null for strings/numbers/arrays or false for booleans.
    Return only valid JSON and no explanations.

    {
      "constraints": {
        "provider": <[string]|null>,
        "deployment_type": <string|null>,
        "open_weights": <boolean|null>,
        "max_latency_sec": <float|null>,
        "max_input_cost_per_1m_tokens": <float|null>,
        "max_output_cost_per_1m_tokens": <float|null>,
        "min_context_window": <int|null>,
        "required_languages": <[string]|null>,
        "must_support_tool_calling": <boolean|null>,
        "must_support_multimodality": <boolean|null>,
        "min_reasoning_score": <float|null>,
        "min_quality_score": <float|null>,
        "min_throughput_rps": <float|null>
      },
      "priorities": {
        "cost": <float>,
        "latency": <float>,
        "reasoning": <float>,
        "context_window": <float>,
        "quality": <float>,
        "tool_calling": <float>,
        "throughput": <float>,
        "openness": <float>
      },
      "use_case_profile": {
        "category": <string>,
        "primary_goal": <string>,
        "risk_level": <string>,
        "notes": <string|null>
      }
    }

    Rules:
    1. priorities must sum to 1.0
    2. provider must be a list like ["openai"], ["anthropic"], ["mistral"], ["meta"], or null
    3. deployment_type must be one of:
       ["api", "self-hosted", "either", null]
    4. risk_level must be one of:
       ["Low", "Medium", "High"]
    5. category can be one of:
       ["chatbot", "assistant", "rag", "agent", "classification", "summarization",
        "recommendation", "search", "copilot", "other"]
    6. required_languages should be ISO-639-3 codes when possible, e.g. ["eng","fra","ara"]
    7. If the user says "open-source models" or equivalent, set open_weights=true
    8. If the user says "only OpenAI models", set provider=["openai"]
    9. If latency is important but no exact threshold is provided, reflect that in priorities instead of inventing a hard threshold
    10. If accuracy/reasoning is emphasized, increase reasoning and quality weights
    11. If cost-effectiveness is emphasized, increase cost weight
    12. If concurrency or scale is emphasized, increase throughput weight
    13. If tool use / agent / API calling is implied, increase tool_calling weight and set must_support_tool_calling=true when clearly required

    Return JSON only.
    """

    role = "You are an expert metadata-extraction and LLM selection agent."
    task = extraction_prompt + "\nHere is the use case description:\n" + use_case_description
    extracted = gpt_oneshot(role, task, temperature=0.0)

    try:
        params = json.loads(extracted)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model did not return valid JSON:\n{extracted}") from e

    print("\nExtracted constraints:")
    print(json.dumps(params["constraints"], indent=2))

    print("\nExtracted priorities:")
    print(json.dumps(params["priorities"], indent=2))

    print("\nUse case profile:")
    print(json.dumps(params["use_case_profile"], indent=2))

    # ----------------------------
    # 4) Read model catalog CSV
    # ----------------------------
    model_catalog_path = str(input("\nEnter path to the LLM model catalog CSV: ").strip())
    if not os.path.exists(model_catalog_path):
        raise FileNotFoundError(f"CSV not found: {model_catalog_path}")

    df = pd.read_csv(model_catalog_path)

    # Expected columns in CSV
    expected_columns = [
        "model_name",
        "provider",
        "deployment_type",
        "open_weights",
        "input_cost_per_1m_tokens",
        "output_cost_per_1m_tokens",
        "avg_latency_sec",
        "context_window",
        "reasoning_score",
        "quality_score",
        "tool_calling",
        "multimodal",
        "throughput_rps",
        "languages",
        "benchmark_source",
        "release_date",
    ]

    missing_cols = [c for c in expected_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "The model catalog CSV is missing the following required columns:\n"
            + "\n".join(missing_cols)
        )

    # ----------------------------
    # 5) Helpers
    # ----------------------------
    def parse_languages(value: Any) -> List[str]:
        if pd.isna(value):
            return []
        if isinstance(value, list):
            return [str(x).strip().lower() for x in value]
        text = str(value).strip()
        if not text:
            return []
        # Accept formats like "eng,fra" or '["eng","fra"]'
        if text.startswith("[") and text.endswith("]"):
            try:
                arr = json.loads(text)
                return [str(x).strip().lower() for x in arr]
            except Exception:
                pass
        return [x.strip().lower() for x in text.split(",") if x.strip()]

    def language_match_count(required: set, candidate_langs: List[str]) -> int:
        candidate = {lang.split("-")[0].lower() for lang in candidate_langs}
        return len(required & candidate)

    def normalize_series(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        if s.isna().all():
            return pd.Series([0.0] * len(series), index=series.index)

        min_val = s.min()
        max_val = s.max()

        if pd.isna(min_val) or pd.isna(max_val) or min_val == max_val:
            return pd.Series([1.0] * len(series), index=series.index)

        normalized = (s - min_val) / (max_val - min_val)
        return normalized if higher_is_better else 1 - normalized

    def hard_filter_models(df_in: pd.DataFrame, req: Dict[str, Any]) -> pd.DataFrame:
        df_filtered = df_in.copy()

        # Normalize booleans
        bool_cols = ["open_weights", "tool_calling", "multimodal"]
        for col in bool_cols:
            df_filtered[col] = df_filtered[col].astype(str).str.lower().map(
                {"true": True, "false": False}
            ).fillna(df_filtered[col])

        # Provider
        if req["provider"] is not None:
            allowed = {x.strip().lower() for x in req["provider"]}
            df_filtered = df_filtered[
                df_filtered["provider"].astype(str).str.lower().isin(allowed)
            ]

        # Deployment type
        if req["deployment_type"] is not None and req["deployment_type"] != "either":
            df_filtered = df_filtered[
                df_filtered["deployment_type"].astype(str).str.lower() == req["deployment_type"].lower()
            ]

        # Open weights
        if req["open_weights"] is True:
            df_filtered = df_filtered[df_filtered["open_weights"] == True]

        # Hard thresholds
        if req["max_latency_sec"] is not None:
            tmp = df_filtered[df_filtered["avg_latency_sec"] <= req["max_latency_sec"]]
            if not tmp.empty:
                df_filtered = tmp

        if req["max_input_cost_per_1m_tokens"] is not None:
            tmp = df_filtered[
                df_filtered["input_cost_per_1m_tokens"] <= req["max_input_cost_per_1m_tokens"]
            ]
            if not tmp.empty:
                df_filtered = tmp

        if req["max_output_cost_per_1m_tokens"] is not None:
            tmp = df_filtered[
                df_filtered["output_cost_per_1m_tokens"] <= req["max_output_cost_per_1m_tokens"]
            ]
            if not tmp.empty:
                df_filtered = tmp

        if req["min_context_window"] is not None:
            tmp = df_filtered[df_filtered["context_window"] >= req["min_context_window"]]
            if not tmp.empty:
                df_filtered = tmp

        if req["min_reasoning_score"] is not None:
            tmp = df_filtered[df_filtered["reasoning_score"] >= req["min_reasoning_score"]]
            if not tmp.empty:
                df_filtered = tmp

        if req["min_quality_score"] is not None:
            tmp = df_filtered[df_filtered["quality_score"] >= req["min_quality_score"]]
            if not tmp.empty:
                df_filtered = tmp

        if req["min_throughput_rps"] is not None:
            tmp = df_filtered[df_filtered["throughput_rps"] >= req["min_throughput_rps"]]
            if not tmp.empty:
                df_filtered = tmp

        if req["must_support_tool_calling"] is True:
            tmp = df_filtered[df_filtered["tool_calling"] == True]
            if not tmp.empty:
                df_filtered = tmp

        if req["must_support_multimodality"] is True:
            tmp = df_filtered[df_filtered["multimodal"] == True]
            if not tmp.empty:
                df_filtered = tmp

        # Languages: keep best matching subset
        if req["required_languages"] is not None:
            required = {x.strip().lower() for x in req["required_languages"]}
            if required:
                df_filtered["lang_match_count"] = df_filtered["languages"].apply(
                    lambda x: language_match_count(required, parse_languages(x))
                )
                max_match = df_filtered["lang_match_count"].max()
                if pd.notna(max_match):
                    df_filtered = df_filtered[df_filtered["lang_match_count"] == max_match]

        return df_filtered.reset_index(drop=True)

    def compute_weighted_score(df_in: pd.DataFrame, priorities: Dict[str, float]) -> pd.DataFrame:
        df_scored = df_in.copy()

        # Normalize score components
        df_scored["score_cost_input"] = normalize_series(
            df_scored["input_cost_per_1m_tokens"], higher_is_better=False
        )
        df_scored["score_cost_output"] = normalize_series(
            df_scored["output_cost_per_1m_tokens"], higher_is_better=False
        )
        df_scored["score_cost"] = (df_scored["score_cost_input"] + df_scored["score_cost_output"]) / 2

        df_scored["score_latency"] = normalize_series(
            df_scored["avg_latency_sec"], higher_is_better=False
        )
        df_scored["score_reasoning"] = normalize_series(
            df_scored["reasoning_score"], higher_is_better=True
        )
        df_scored["score_context_window"] = normalize_series(
            df_scored["context_window"], higher_is_better=True
        )
        df_scored["score_quality"] = normalize_series(
            df_scored["quality_score"], higher_is_better=True
        )
        df_scored["score_throughput"] = normalize_series(
            df_scored["throughput_rps"], higher_is_better=True
        )

        # Boolean scores
        df_scored["score_tool_calling"] = df_scored["tool_calling"].astype(str).str.lower().map(
            {"true": 1.0, "false": 0.0}
        ).fillna(0.0)

        df_scored["score_openness"] = df_scored["open_weights"].astype(str).str.lower().map(
            {"true": 1.0, "false": 0.0}
        ).fillna(0.0)

        # Weighted global score
        df_scored["global_score"] = (
            priorities["cost"] * df_scored["score_cost"]
            + priorities["latency"] * df_scored["score_latency"]
            + priorities["reasoning"] * df_scored["score_reasoning"]
            + priorities["context_window"] * df_scored["score_context_window"]
            + priorities["quality"] * df_scored["score_quality"]
            + priorities["tool_calling"] * df_scored["score_tool_calling"]
            + priorities["throughput"] * df_scored["score_throughput"]
            + priorities["openness"] * df_scored["score_openness"]
        )

        return df_scored

    def build_explanation(row: pd.Series, priorities: Dict[str, float]) -> str:
        top_dims = sorted(
            [
                ("cost", priorities["cost"]),
                ("latency", priorities["latency"]),
                ("reasoning", priorities["reasoning"]),
                ("context_window", priorities["context_window"]),
                ("quality", priorities["quality"]),
                ("tool_calling", priorities["tool_calling"]),
                ("throughput", priorities["throughput"]),
                ("openness", priorities["openness"]),
            ],
            key=lambda x: x[1],
            reverse=True,
        )[:3]

        reasons = []
        for dim, _ in top_dims:
            if dim == "cost":
                reasons.append(
                    f"cost input/output={row['input_cost_per_1m_tokens']}/{row['output_cost_per_1m_tokens']}"
                )
            elif dim == "latency":
                reasons.append(f"latency={row['avg_latency_sec']} sec")
            elif dim == "reasoning":
                reasons.append(f"reasoning_score={row['reasoning_score']}")
            elif dim == "context_window":
                reasons.append(f"context_window={row['context_window']}")
            elif dim == "quality":
                reasons.append(f"quality_score={row['quality_score']}")
            elif dim == "tool_calling":
                reasons.append(f"tool_calling={row['tool_calling']}")
            elif dim == "throughput":
                reasons.append(f"throughput_rps={row['throughput_rps']}")
            elif dim == "openness":
                reasons.append(f"open_weights={row['open_weights']}")

        return " | ".join(reasons)

    # ----------------------------
    # 6) Filter + score
    # ----------------------------
    filtered = hard_filter_models(df, params["constraints"])

    if filtered.empty:
        print("\nNo exact match found after hard filtering. Falling back to full catalog scoring.\n")
        filtered = df.copy()

    scored = compute_weighted_score(filtered, params["priorities"])
    scored["recommendation_rationale"] = scored.apply(
        lambda row: build_explanation(row, params["priorities"]), axis=1
    )

    ranked = scored.sort_values(
        by=["global_score", "reasoning_score", "quality_score"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    # ----------------------------
    # 7) Save results
    # ----------------------------
    output_path = str(input("\nEnter output folder path: ").strip())
    os.makedirs(output_path, exist_ok=True)

    output_cols = [
        "model_name",
        "provider",
        "deployment_type",
        "open_weights",
        "input_cost_per_1m_tokens",
        "output_cost_per_1m_tokens",
        "avg_latency_sec",
        "context_window",
        "reasoning_score",
        "quality_score",
        "tool_calling",
        "multimodal",
        "throughput_rps",
        "languages",
        "benchmark_source",
        "release_date",
        "global_score",
        "recommendation_rationale",
    ]

    ranked[output_cols].to_csv(
        os.path.join(output_path, "LLMAdvisor_BenchmarkResults.csv"),
        index=False
    )

    # Save extracted request metadata as well
    with open(os.path.join(output_path, "LLMAdvisor_ExtractedUseCase.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    # Display top results
    print("\nTop 5 recommended models:\n")
    print(
        ranked[
            [
                "model_name",
                "provider",
                "global_score",
                "input_cost_per_1m_tokens",
                "output_cost_per_1m_tokens",
                "avg_latency_sec",
                "reasoning_score",
                "quality_score",
                "recommendation_rationale",
            ]
        ].head(5).to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()