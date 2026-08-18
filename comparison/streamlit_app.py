import streamlit as st
from rag_utils import (
    load_embedder,
    build_indexes,
    load_llm,
    recommend_brands,
    generate_multi_comparison,
)

st.set_page_config(page_title="Product Comparison Tool", page_icon="🔍", layout="centered")

st.title("🔍 Product Comparison Tool")
st.caption("Search a product — we'll recommend matching brands, you pick who to compare against.")

COMPANY_JSON = "curaa_amazon_dataset.json"
AMAZON_JSON = "amazon_products.json"
NUM_BRANDS_TO_SHOW = 4

# Cache the heavy objects so they only load once per server session,
# not once per Streamlit rerun.

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return load_embedder()


@st.cache_resource(show_spinner="Building product indexes...")
def get_indexes(_embedder):
    return build_indexes(COMPANY_JSON, AMAZON_JSON, _embedder)


@st.cache_resource(show_spinner="Connecting to Claude (Bedrock)...")
def get_llm():
    return load_llm()


with st.spinner("Warming up..."):
    embedder = get_embedder()
    company_index, amazon_index = get_indexes(embedder)
    bedrock_client, bedrock_model_name = get_llm()

st.success(
    f"Ready — {len(company_index.products)} CÜRAA products, "
    f"{len(amazon_index.products)} competitor products indexed."
)

# Session state: remembers the recommendation step's results across reruns
# (Streamlit reruns the whole script on every widget interaction, e.g. ticking a checkbox).
if "reco_query" not in st.session_state:
    st.session_state.reco_query = None
    st.session_state.company_hit = None
    st.session_state.brand_hits = None
    st.session_state.comparison_result = None

# STEP 1 — Search

query = st.text_input("What product is the customer searching for?", placeholder="e.g. cordless hand mixer for baking")
search = st.button("Search", type="primary", disabled=not query)

if search and query:
    st.session_state.comparison_result = None  # clear any previous comparison
    with st.spinner("Finding the best CÜRAA match and top competing brands..."):
        company_hit, brand_hits, error = recommend_brands(
            query, company_index, amazon_index, num_brands=NUM_BRANDS_TO_SHOW
        )
    if error:
        st.error(error)
        st.session_state.reco_query = None
    else:
        st.session_state.reco_query = query
        st.session_state.company_hit = company_hit
        st.session_state.brand_hits = brand_hits

# STEP 2 — Show CÜRAA match + brand recommendations, let customer pick

if st.session_state.reco_query:
    company_product, company_score = st.session_state.company_hit

    st.divider()
    st.subheader("Your CÜRAA product")
    st.caption(f"Matched for: \"{st.session_state.reco_query}\" · similarity {company_score:.2f}")
    with st.container(border=True):
        st.markdown(f"**{company_product.get('name', 'Unnamed product')}**")
        price_signal = company_product.get("price_signal") or {}
        price = price_signal.get("current_price_inr")
        if price:
            st.write(f"₹{price}")
        st.caption(company_product.get("features", ""))
        with st.expander("Full details"):
            st.json(company_product)

    st.subheader(f"Similar products from {len(st.session_state.brand_hits)} other brands")
    st.caption("Tick the ones you'd like to compare against, then hit Compare.")

    selected_indices = []
    cols = st.columns(min(len(st.session_state.brand_hits), 2))
    for i, (product, score) in enumerate(st.session_state.brand_hits):
        col = cols[i % len(cols)]
        with col:
            with st.container(border=True):
                checked = st.checkbox(
                    f"**{product.get('brand', 'Unknown brand')}**",
                    key=f"brand_pick_{i}_{st.session_state.reco_query}",
                )
                st.write(product.get("name", "Unnamed product"))
                price_signal = product.get("price_signal") or {}
                price = price_signal.get("current_price_inr")
                if price:
                    st.write(f"₹{price}")
                st.caption(f"Similarity: {score:.2f}")
                with st.expander("Full details"):
                    st.json(product)
                if checked:
                    selected_indices.append(i)

    compare_clicked = st.button(
        "Compare selected",
        type="primary",
        disabled=len(selected_indices) == 0,
    )

    if compare_clicked:
        selected_products = [st.session_state.brand_hits[i][0] for i in selected_indices]
        with st.spinner(f"Claude is comparing your product against {len(selected_products)} selected brand(s)..."):
            comparison_text = generate_multi_comparison(
                bedrock_client,
                bedrock_model_name,
                st.session_state.reco_query,
                company_product,
                selected_products,
            )
        st.session_state.comparison_result = {
            "company_product": company_product,
            "selected_products": selected_products,
            "comparison_text": comparison_text,
        }

# STEP 3 — Side-by-side table + AI verdict

if st.session_state.comparison_result:
    result = st.session_state.comparison_result
    st.divider()
    st.subheader("📊 Side-by-side")

    all_products = [result["company_product"]] + result["selected_products"]
    labels = ["CÜRAA"] + [p.get("brand", "Competitor") for p in result["selected_products"]]

    compare_cols = st.columns(len(all_products))
    for col, product, label in zip(compare_cols, all_products, labels):
        with col:
            st.markdown(f"**{label}**")
            st.write(product.get("name", ""))
            price_signal = product.get("price_signal") or {}
            price = price_signal.get("current_price_inr")
            st.write(f"₹{price}" if price else "Price: not stated")
            st.caption(product.get("features", "")[:200])

    st.subheader("🤖 AI Comparison")
    st.markdown(result["comparison_text"])

st.divider()
st.caption(f"Model: Claude via Amazon Bedrock ({bedrock_model_name}) · Embeddings: sentence-transformers/all-MiniLM-L6-v2")