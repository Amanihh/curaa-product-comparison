import json
import numpy as np
import boto3
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
AWS_REGION = "ap-south-1"
LLM_MODEL_NAME = "global.anthropic.claude-sonnet-4-6"
TOP_K = 1
NUM_BRANDS_DEFAULT = 4


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

def load_products(json_path: str) -> list[dict]:
    """Load a product catalog JSON file. Supports three shapes:
      - a raw list of product dicts
      - {"products": [...]}
      - {"datasets": [{"products": [...]}, {"competitors": [...]}, ...]}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        if "products" in data:
            return data["products"]

        if "datasets" in data:
            products = []
            for dataset in data["datasets"]:
                if not isinstance(dataset, dict):
                    continue
                if "products" in dataset:
                    products.extend(dataset["products"])
                if "competitors" in dataset:
                    products.extend(dataset["competitors"])
            return products

    raise ValueError(
        f"{json_path} must contain a list, 'products', "
        f"or 'datasets' containing products/competitors."
    )


def product_to_text(product: dict) -> str:
    """Flatten an arbitrary product dict into one text blob for embedding.
    Works regardless of exact schema (name/title, price, features, specs, etc.)."""
    parts = []
    for key, value in product.items():
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        elif isinstance(value, dict):
            value = ", ".join(f"{k}: {v}" for k, v in value.items())
        parts.append(f"{key}: {value}")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# EMBEDDING INDEX  (the "R" in RAG — retrieval)
# ---------------------------------------------------------------------------

class ProductIndex:
    """Wraps a product catalog + its embeddings for similarity search."""

    def __init__(self, products: list[dict], embedder: SentenceTransformer):
        self.products = products
        self.texts = [product_to_text(p) for p in products]
        self.embedder = embedder
        self.embeddings = embedder.encode(
            self.texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    def _similarities(self, query: str) -> np.ndarray:
        query_vec = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        return cosine_similarity(query_vec, self.embeddings)[0]

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[dict, float]]:
        """Return the top_k most similar products overall (may include duplicate brands)."""
        sims = self._similarities(query)
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.products[i], float(sims[i])) for i in top_idx]

    def search_by_brand(
        self, query: str, num_brands: int = NUM_BRANDS_DEFAULT, pool_size: int = 40
    ) -> list[tuple[dict, float]]:
        """Retrieve the single best-matching product from each of the N most relevant
        DISTINCT brands. Pulls a wide candidate pool first (`pool_size`), then walks it
        in similarity order, keeping the first (highest-scoring) hit per brand until
        `num_brands` distinct brands are covered.

        This is what powers the "recommend 3-4 brands, let the customer pick" flow —
        it guarantees the options shown aren't just colour variants of one brand.
        """
        sims = self._similarities(query)
        ranked_idx = np.argsort(sims)[::-1][:pool_size]

        seen_brands = set()
        results = []
        for i in ranked_idx:
            product = self.products[i]
            brand = (product.get("brand") or "Unknown").strip()
            if brand in seen_brands:
                continue
            seen_brands.add(brand)
            results.append((product, float(sims[i])))
            if len(results) >= num_brands:
                break

        return results


def load_embedder(model_name: str = EMBED_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def build_indexes(company_json_path: str, amazon_json_path: str, embedder: SentenceTransformer):
    company_products = load_products(company_json_path)
    amazon_products = load_products(amazon_json_path)
    company_index = ProductIndex(company_products, embedder)
    amazon_index = ProductIndex(amazon_products, embedder)
    return company_index, amazon_index


# ---------------------------------------------------------------------------
# LLM CLIENT  (Claude via Amazon Bedrock)
# ---------------------------------------------------------------------------

def load_llm(model_name: str = LLM_MODEL_NAME):
    """Create a Bedrock runtime client. Returns (client, model_name) so callers
    don't need to change how they invoke it."""
    client = boto3.client("bedrock-runtime", region_name=AWS_REGION)
    return client, model_name


def _invoke_claude(client, model_name: str, system_prompt: str, user_prompt: str,
                    max_output_tokens: int(1000), temperature: float) -> str:
    """Shared low-level call to Bedrock's Claude Messages API."""
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_output_tokens,
        "temperature": temperature,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }

    response = client.invoke_model(modelId=model_name, body=json.dumps(body))
    result = json.loads(response["body"].read())
    text = result["content"][0]["text"].strip()

    stop_reason = result.get("stop_reason")
    if stop_reason not in ("end_turn", "stop_sequence", None):
        text += (
            f"\n\n[Note: response ended early — stop_reason={stop_reason}. "
            f"If this is max_tokens, try raising max_output_tokens.]"
        )

    return text


# ---------------------------------------------------------------------------
# PROMPTS  (the "G" in RAG — generation)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an impartial product comparison assistant working for a retail company.
You will be given details of ONE of the company's own products and ONE similar competing product
sold on Amazon, both retrieved because they closely match the customer's search.

Your job:
1. Compare the two products fairly across: price, key features/specs, build quality, and overall value for money.
2. Do NOT invent facts that are not present in the given product data — if a detail is missing, say so rather than guessing.
3. Call out concrete differences (not vague statements like "both are good").
4. End with a clear, one-line verdict: which product is the better choice, and for what kind of buyer, or state that it's a close tie and why.

Keep the tone helpful and neutral — the customer is trying to make a genuine buying decision, not read marketing copy."""


SYSTEM_PROMPT_MULTI = """You are an impartial product comparison assistant working for a retail company.
You will be given details of ONE of the company's own products and SEVERAL competing products
sold on Amazon (2-4 of them), all retrieved because they closely match the customer's search and
were selected by the customer themselves for a side-by-side comparison.

Your job:
1. Compare all products fairly across: price, key features/specs, build quality, and overall value for money.
2. Do NOT invent facts that are not present in the given product data — if a detail is missing, say so rather than guessing.
3. Call out concrete differences between products (not vague statements like "both are good").
4. Structure your answer with a short comparison table or bullet breakdown covering all products, followed by a clear verdict.
5. End with a clear verdict: which product is the better choice overall, and which specific product(s) suit which kind of buyer. If it's a close call between two, say so and why.

Keep the tone helpful and neutral — the customer is trying to make a genuine buying decision, not read marketing copy."""


def build_comparison_prompt(user_query: str, company_product: dict, amazon_product: dict) -> str:
    return f"""Customer search query: "{user_query}"

--- Company Product ---
{json.dumps(company_product, indent=2, ensure_ascii=False)}

--- Amazon Product (competitor) ---
{json.dumps(amazon_product, indent=2, ensure_ascii=False)}

Please compare these two products for the customer."""


def build_multi_comparison_prompt(user_query: str, company_product: dict, amazon_products: list[dict]) -> str:
    competitor_blocks = "\n\n".join(
        f"--- Amazon Product (competitor {i + 1}) ---\n{json.dumps(p, indent=2, ensure_ascii=False)}"
        for i, p in enumerate(amazon_products)
    )
    return f"""Customer search query: "{user_query}"

--- Company Product ---
{json.dumps(company_product, indent=2, ensure_ascii=False)}

{competitor_blocks}

Please compare the company product against all {len(amazon_products)} selected competitor(s) for the customer."""


def generate_comparison(client, model_name: str, user_query: str, company_product: dict, amazon_product: dict,
                         max_output_tokens: int = 1024, temperature: float = 0.4) -> str:
    """1-vs-1 comparison: company product vs. a single competitor."""
    user_prompt = build_comparison_prompt(user_query, company_product, amazon_product)
    return _invoke_claude(client, model_name, SYSTEM_PROMPT, user_prompt, max_output_tokens, temperature)


def generate_multi_comparison(client, model_name: str, user_query: str, company_product: dict,
                               amazon_products: list[dict], max_output_tokens: int = 1536,
                               temperature: float = 0.4) -> str:
    """1-vs-many comparison: company product vs. 2-4 customer-selected competitors."""
    user_prompt = build_multi_comparison_prompt(user_query, company_product, amazon_products)
    return _invoke_claude(client, model_name, SYSTEM_PROMPT_MULTI, user_prompt, max_output_tokens, temperature)


# ---------------------------------------------------------------------------
# END-TO-END CONVENIENCE FUNCTIONS
# ---------------------------------------------------------------------------

def compare_product(user_query: str, company_index: ProductIndex, amazon_index: ProductIndex,
                     client, model_name: str, top_k: int = TOP_K):
    """Original single-search pipeline: retrieve best match from each catalog, then compare.
    Returns (company_product, amazon_product, (company_score, amazon_score), comparison_text)."""
    company_hits = company_index.search(user_query, top_k=top_k)
    amazon_hits = amazon_index.search(user_query, top_k=top_k)

    if not company_hits or not amazon_hits:
        return None, None, None, "No matching products found in one or both catalogs."

    company_product, company_score = company_hits[0]
    amazon_product, amazon_score = amazon_hits[0]

    comparison_text = generate_comparison(client, model_name, user_query, company_product, amazon_product)
    return company_product, amazon_product, (company_score, amazon_score), comparison_text


def recommend_brands(user_query: str, company_index: ProductIndex, amazon_index: ProductIndex,
                      num_brands: int = NUM_BRANDS_DEFAULT):
    """Step 1 of the 'pick your brands' flow: retrieve the best CÜRAA match, plus the top
    matching product from up to `num_brands` distinct competing brands, for the customer to
    choose from before running the AI comparison.

    Returns ((company_product, company_score), brand_hits, error) where brand_hits is a
    list of (product, score) tuples, one per distinct brand. error is None on success,
    or a message string if no CÜRAA match was found.
    """
    company_hits = company_index.search(user_query, top_k=1)
    if not company_hits:
        return None, None, "No matching CÜRAA product found for this search."

    company_hit = company_hits[0]
    brand_hits = amazon_index.search_by_brand(user_query, num_brands=num_brands)
    return company_hit, brand_hits, None