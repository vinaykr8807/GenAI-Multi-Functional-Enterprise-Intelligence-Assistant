import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timedelta
import sys
import os

# Add src directory to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from domain_config import DOMAIN_CONFIG
except ImportError:
    # Import the full DOMAIN_CONFIG from src
    DOMAIN_CONFIG = {
        "analytics": {
            "keywords": ["sales", "revenue", "kpi", "trend", "analytics", "performance", "drop", "increase", "quarter", "growth", "forecast", "cac", "customer acquisition", "retention", "cohort", "correlation", "conversion", "compare", "comparison", "year-over-year", "yoy", "predict", "project", "underperforming", "segments"],
            "data_sources": ["sales", "products", "reviews", "invoices", "cac"],
            "rag_filters": ["sales", "revenue", "analytics", "performance", "metrics", "kpi", "cac", "customer acquisition", "retention", "cohort"],
            "required_fields": ["Sales", "Order Date", "Category", "Profit"],
            "query_specific_filters": {
                "cac": ["customer acquisition cost", "cac", "marketing spend", "conversion rate", "acquisition"],
                "retention": ["retention", "cohort", "customer lifetime", "churn", "repeat customers"],
                "correlation": ["correlation", "relationship", "marketing spend", "conversion", "channel performance"],
                "forecast": ["forecast", "prediction", "trend", "future", "projection", "growth"],
                "comparison": ["compare", "comparison", "category", "product", "segment", "performance"]
            }
        },
        "support": {
            "keywords": ["refund", "policy", "return", "customer", "support", "help", "warranty", "damaged", "replacement", "cancel", "subscription", "shipping address", "loyalty program"],
            "data_sources": ["support"],
            "rag_filters": ["policy", "refund", "return", "warranty", "customer service", "support"],
            "required_fields": ["category", "instruction"],
            "query_specific_filters": {
                "damaged": ["damaged", "broken", "defective", "replacement", "return"],
                "subscription": ["subscription", "cancel", "refund", "prorated", "billing"],
                "warranty": ["warranty", "coverage", "claim", "repair", "12 months"],
                "shipping": ["shipping", "address", "delivery", "change", "redirect"],
                "loyalty": ["loyalty", "program", "points", "rewards", "benefits"]
            }
        },
        "marketing": {
            "keywords": ["campaign", "marketing", "post", "linkedin", "social", "content", "instagram", "email", "cta", "twitter", "facebook", "hashtag", "subject line", "thread", "thought leadership", "millennials", "flash sale", "ctas", "call to action", "expansion", "announce", "european", "markets"],
            "data_sources": ["marketing", "products"],
            "rag_filters": ["marketing", "campaign", "social media", "content", "advertising", "email marketing", "company", "product", "brand", "announcement"],
            "required_fields": [],
            "query_specific_filters": {
                "instagram": ["instagram", "post", "hashtag", "visual", "millennials", "eco-friendly"],
                "email": ["email", "subject line", "flash sale", "newsletter", "promotion"],
                "linkedin": ["linkedin", "thought leadership", "article", "professional", "industry"],
                "twitter": ["twitter", "thread", "tweet", "expansion", "announcement", "european", "markets", "company"],
                "cta": ["cta", "call to action", "banner", "homepage", "conversion"]
            }
        },
        "compliance": {
            "keywords": ["compliance", "regulation", "gdpr", "hr policy", "legal", "soc 2", "code of conduct", "data retention", "incident response", "privacy"],
            "data_sources": [],
            "rag_filters": ["compliance", "policy", "regulation", "gdpr", "legal", "privacy", "security"],
            "required_fields": [],
            "query_specific_filters": {
                "gdpr": ["gdpr", "data processing", "eu", "privacy", "personal data"],
                "soc2": ["soc 2", "type ii", "cloud services", "security", "audit"],
                "conduct": ["code of conduct", "ethics", "conflicts", "gifts", "employee"],
                "retention": ["data retention", "financial records", "storage", "archive"],
                "incident": ["incident response", "security breach", "detection", "emergency"]
            }
        },
        "operations": {
            "keywords": ["risk", "bottleneck", "operations", "decision", "supply chain", "fulfillment", "supplier", "inventory", "production", "downtime", "outsourcing", "mitigation", "stock levels", "turnover", "warehouse", "production line", "trade-offs", "in-house"],
            "data_sources": ["purchase_orders", "shipping", "invoices"],
            "rag_filters": ["operations", "supply chain", "logistics", "inventory", "production", "fulfillment"],
            "required_fields": [],
            "query_specific_filters": {
                "bottleneck": ["bottleneck", "fulfillment", "process", "delay", "efficiency"],
                "risk": ["risk", "supplier", "disruption", "mitigation", "assessment"],
                "inventory": ["inventory", "stock", "turnover", "warehouse", "optimization"],
                "downtime": ["downtime", "production line", "maintenance", "equipment", "cost"],
                "outsourcing": ["outsourcing", "in-house", "manufacturing", "trade-offs", "supplier"]
            }
        }
    }

# Page configuration MUST be first Streamlit command
st.set_page_config(
    page_title="Enterprise AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS from external file
def load_css():
    try:
        with open("styles.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("styles.css not found - using default styling")

load_css()

# Initialize session state
if 'query' not in st.session_state:
    st.session_state.query = ''

@st.cache_resource
def load_pipeline():
    import faiss
    from sentence_transformers import SentenceTransformer
    from scipy.sparse import load_npz
    index = faiss.read_index("enterprise_rag.faiss")
    texts = pickle.load(open("rag_texts.pkl", "rb"))
    metadata = pickle.load(open("rag_metadata.pkl", "rb"))
    tfidf = pickle.load(open("rag_tfidf_vectorizer.pkl", "rb"))
    tfidf_matrix = load_npz("rag_tfidf_matrix.npz")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return {"index": index, "texts": texts, "metadata": metadata, "tfidf": tfidf, "tfidf_matrix": tfidf_matrix, "embedding_model": embedding_model}

@st.cache_resource
def load_llm():
    import os
    # Allow model/host override without code changes
    # Default to 4B model for faster CPU inference (12B can timeout on CPU)
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    return {"host": host, "model": model}

def detect_intent(query):
    """Enhanced intent detection with scoring"""
    query_lower = query.lower()
    scores = {}
    
    for domain, config in DOMAIN_CONFIG.items():
        score = sum(1 for keyword in config['keywords'] if keyword in query_lower)
        scores[domain] = score
    
    # Return domain with highest score, or general if no matches
    max_score = max(scores.values())
    if max_score > 0:
        return max(scores, key=scores.get)
    return "general"

def detect_query_type(query, intent):
    """Detect specific query type within a domain for targeted filtering"""
    query_lower = query.lower()
    
    if intent not in DOMAIN_CONFIG or 'query_specific_filters' not in DOMAIN_CONFIG[intent]:
        return None
    
    query_types = DOMAIN_CONFIG[intent]['query_specific_filters']
    
    # Score each query type
    scores = {}
    for qtype, keywords in query_types.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            scores[qtype] = score
    
    # Return the highest scoring query type
    if scores:
        return max(scores, key=scores.get)
    return None

def retrieve_context(query, pipeline, intent="general", top_k=10):
    """Enhanced domain-specific RAG retrieval with query-specific filtering"""
    query_emb = pipeline["embedding_model"].encode(query).reshape(1, -1).astype(np.float32)
    query_lower = query.lower()
    
    # Detect specific query type for more targeted filtering
    query_type = detect_query_type(query, intent)
    
    # Get more candidates for filtering (5x for better diversity)
    distances, indices = pipeline["index"].search(query_emb, top_k * 5)
    
    contexts = []
    seen_texts = set()  # Avoid duplicates
    
    for idx in indices[0]:
        metadata = pipeline["metadata"][idx]
        text = pipeline["texts"][idx]
        source = metadata.get('source', '').lower()
        text_lower = text.lower()
        
        # Skip duplicates
        text_hash = text[:100]
        if text_hash in seen_texts:
            continue
        
        # Calculate relevance score
        relevance_score = 0
        
        # Domain-specific filtering
        if intent in DOMAIN_CONFIG:
            filters = DOMAIN_CONFIG[intent]['rag_filters']
            domain_match = sum(1 for f in filters if f in source or f in text_lower)
            relevance_score += domain_match * 2
            
            # Query-specific filtering (higher weight)
            if query_type and 'query_specific_filters' in DOMAIN_CONFIG[intent]:
                specific_filters = DOMAIN_CONFIG[intent]['query_specific_filters'].get(query_type, [])
                specific_match = sum(1 for f in specific_filters if f in source or f in text_lower)
                relevance_score += specific_match * 5  # Higher weight for query-specific matches
            
            # Direct query keyword matching (highest weight)
            query_words = [w for w in query_lower.split() if len(w) > 3]
            direct_match = sum(1 for w in query_words if w in text_lower)
            relevance_score += direct_match * 3
        
        # For marketing domain, be more lenient - accept any relevant content
        # Marketing often needs general company/product info even without exact keyword matches
        threshold = 1 if intent == "marketing" else 3
        
        # Only include if relevance score is above threshold
        if relevance_score >= threshold or intent == "general":
            contexts.append({
                "text": text,
                "metadata": metadata,
                "distance": float(distances[0][list(indices[0]).index(idx)]),
                "relevance_score": relevance_score
            })
            seen_texts.add(text_hash)
        
        if len(contexts) >= top_k * 2:
            break
    
    # If we didn't find enough contexts for marketing, add top semantic matches
    if intent == "marketing" and len(contexts) < top_k:
        for idx in indices[0]:
            if len(contexts) >= top_k:
                break
            metadata = pipeline["metadata"][idx]
            text = pipeline["texts"][idx]
            text_hash = text[:100]
            if text_hash not in seen_texts:
                contexts.append({
                    "text": text,
                    "metadata": metadata,
                    "distance": float(distances[0][list(indices[0]).index(idx)]),
                    "relevance_score": 1  # Base score for semantic match
                })
                seen_texts.add(text_hash)
    
    # Sort by combined score: semantic similarity + relevance
    contexts.sort(key=lambda x: (x['relevance_score'] * -1, x['distance']))
    
    return contexts[:top_k]

def load_all_structured_data():
    """Load ALL CSV datasets for comprehensive analysis"""
    data = {}
    try:
        data['sales'] = pd.read_csv("Data/Structued Data/Sample - Superstore.csv")
    except: pass
    try:
        data['support'] = pd.read_csv("Data/Structued Data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
    except: pass
    try:
        data['products'] = pd.read_csv("Data/Amazon E-commerce Products and Reviews Dataset/products.csv")
    except: pass
    try:
        data['reviews'] = pd.read_csv("Data/Amazon E-commerce Products and Reviews Dataset/reviews.csv")
    except: pass
    try:
        data['marketing'] = pd.read_csv("Data/synthetic_data/marketing_samples.csv")
    except: pass
    try:
        data['cac'] = pd.read_csv("Data/synthetic_data/cac_data.csv")
    except: pass
    try:
        data['invoices'] = pd.read_csv("Data/Extracted_PDFs/invoices_extracted.csv")
    except: pass
    try:
        data['purchase_orders'] = pd.read_csv("Data/Extracted_PDFs/purchase_orders_extracted.csv")
    except: pass
    try:
        data['shipping'] = pd.read_csv("Data/Extracted_PDFs/shipping_orders_extracted.csv")
    except: pass
    return data

def create_analytics_visuals(df, query="", all_data=None):
    """Create query-specific analytics visuals"""
    if df is None or df.empty:
        return None
    
    visuals = {}
    query_lower = query.lower()
    
    # Detect query type
    is_cac_query = 'cac' in query_lower or 'customer acquisition' in query_lower
    is_retention_query = 'retention' in query_lower or 'cohort' in query_lower
    is_correlation_query = 'correlation' in query_lower or 'correlate' in query_lower
    is_forecast_query = 'forecast' in query_lower or 'predict' in query_lower or 'project' in query_lower
    is_comparison_query = 'compare' in query_lower or 'comparison' in query_lower
    
    # CAC-specific visuals
    if is_cac_query and all_data and 'cac' in all_data and all_data['cac'] is not None:
        cac_df = all_data['cac']
        # CAC trend over quarters
        if 'quarter' in cac_df.columns and 'cac' in cac_df.columns:
            fig1 = px.line(cac_df, x='quarter', y='cac', title='📈 Customer Acquisition Cost Trend', markers=True)
            fig1.update_traces(line_color='#14b8a6', marker=dict(size=10, color='#14b8a6'))
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['cac_trend'] = fig1
        
        # Marketing Spend vs CAC
        if 'marketing_spend' in cac_df.columns and 'cac' in cac_df.columns:
            fig2 = px.scatter(cac_df, x='marketing_spend', y='cac', size='new_customers', 
                             title='💰 Marketing Spend vs CAC', hover_data=['quarter'])
            fig2.update_traces(marker_color='#14b8a6')
            fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['cac_vs_spend'] = fig2
        
        # Conversion Rate Trend
        if 'conversion_rate' in cac_df.columns:
            cac_df_copy = cac_df.copy()
            cac_df_copy['conversion_rate_num'] = cac_df_copy['conversion_rate'].str.rstrip('%').astype(float)
            fig3 = px.line(cac_df_copy, x='quarter', y='conversion_rate_num', 
                          title='📊 Conversion Rate Trend', markers=True)
            fig3.update_traces(line_color='#f59e0b', marker=dict(size=10, color='#f59e0b'))
            fig3.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', 
                             yaxis_title='Conversion Rate (%)', height=400)
            visuals['conversion_trend'] = fig3
    
    # Retention/Cohort visuals
    elif is_retention_query and 'Order Date' in df.columns and 'Customer ID' in df.columns:
        df_copy = df.copy()
        df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
        df_copy['YearMonth'] = df_copy['Order Date'].dt.to_period('M').astype(str)
        # Cohort analysis - first purchase month
        df_copy['Cohort'] = df_copy.groupby('Customer ID')['YearMonth'].transform('min')
        cohort_data = df_copy.groupby(['Cohort', 'YearMonth']).size().reset_index(name='Customers')
        fig1 = px.bar(cohort_data, x='YearMonth', y='Customers', color='Cohort',
                     title='👥 Customer Cohort Analysis', barmode='group')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
        visuals['cohort'] = fig1
    
    # Correlation visuals
    elif is_correlation_query:
        if 'Sales' in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) >= 2:
                # Correlation heatmap
                corr_matrix = df[numeric_cols[:5]].corr()
                fig1 = px.imshow(corr_matrix, title='🔗 Correlation Matrix', 
                                color_continuous_scale='RdBu', aspect='auto')
                fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
                visuals['correlation'] = fig1
    
    # Forecasting visuals
    elif is_forecast_query and 'Order Date' in df.columns and 'Sales' in df.columns:
        df_copy = df.copy()
        df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
        df_copy['Month'] = df_copy['Order Date'].dt.to_period('M').astype(str)
        monthly_sales = df_copy.groupby('Month')['Sales'].sum().reset_index()
        # Add simple linear trend for forecast
        fig1 = px.line(monthly_sales, x='Month', y='Sales', title='📈 Revenue Trend & Forecast', markers=True)
        # Add trend line
        z = np.polyfit(range(len(monthly_sales)), monthly_sales['Sales'], 1)
        p = np.poly1d(z)
        monthly_sales['Trend'] = p(range(len(monthly_sales)))
        fig1.add_scatter(x=monthly_sales['Month'], y=monthly_sales['Trend'], 
                        mode='lines', name='Trend Line', line=dict(dash='dash', color='#f59e0b'))
        fig1.update_traces(line_color='#14b8a6', marker=dict(size=10, color='#14b8a6'))
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
        visuals['forecast'] = fig1
    
    # Comparison visuals
    elif is_comparison_query and 'Category' in df.columns and 'Sales' in df.columns:
        df_copy = df.copy()
        if 'Order Date' in df.columns:
            df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
            df_copy['Month'] = df_copy['Order Date'].dt.to_period('M').astype(str)
            # Last 6 months comparison
            recent_months = sorted(df_copy['Month'].unique())[-6:]
            df_recent = df_copy[df_copy['Month'].isin(recent_months)]
            category_comparison = df_recent.groupby(['Category', 'Month'])['Sales'].sum().reset_index()
            fig1 = px.bar(category_comparison, x='Month', y='Sales', color='Category',
                         title='📊 Category Performance Comparison (Last 6 Months)', barmode='group')
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['comparison'] = fig1
        else:
            # Simple category comparison
            category_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False).reset_index()
            fig1 = px.bar(category_sales, x='Category', y='Sales', 
                         title='📊 Category Performance Comparison')
            fig1.update_traces(marker_color='#14b8a6')
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['comparison'] = fig1
    
    # Default/generic visuals if no specific match
    else:
        # Sales trend by quarter
        if 'Order Date' in df.columns and 'Sales' in df.columns:
            df_copy = df.copy()
            df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
            df_copy['Quarter'] = df_copy['Order Date'].dt.to_period('Q').astype(str)
            quarterly_sales = df_copy.groupby('Quarter')['Sales'].sum().reset_index()
            fig1 = px.line(quarterly_sales, x='Quarter', y='Sales', title='📈 Quarterly Sales Trend', markers=True)
            fig1.update_traces(line_color='#14b8a6', marker=dict(size=10, color='#14b8a6'))
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['trend'] = fig1
        
        # Top products by sales
        if 'Product Name' in df.columns and 'Sales' in df.columns:
            top_products = df.groupby('Product Name')['Sales'].sum().nlargest(10).reset_index()
            fig2 = px.bar(top_products, x='Sales', y='Product Name', orientation='h', title='🏆 Top 10 Products by Sales')
            fig2.update_traces(marker_color='#14b8a6')
            fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['products'] = fig2
        
        # Sales by category
        if 'Category' in df.columns and 'Sales' in df.columns:
            category_sales = df.groupby('Category')['Sales'].sum().reset_index()
            fig3 = px.pie(category_sales, values='Sales', names='Category', title='📊 Sales Distribution by Category')
            fig3.update_traces(marker=dict(colors=['#14b8a6', '#0d9488', '#0f766e']))
            fig3.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=400)
            visuals['category'] = fig3
    
    return visuals

def create_support_visuals(df, query=""):
    if df is None or df.empty:
        return None
    
    visuals = {}
    query_lower = query.lower()
    
    # Detect support query type
    is_damaged = 'damaged' in query_lower or 'broken' in query_lower or 'replacement' in query_lower
    is_subscription = 'subscription' in query_lower or 'cancel' in query_lower
    is_warranty = 'warranty' in query_lower
    is_shipping = 'shipping' in query_lower or 'address' in query_lower
    is_loyalty = 'loyalty' in query_lower
    
    if is_damaged or is_subscription or is_warranty or is_shipping or is_loyalty:
        # Policy-specific visuals
        if 'category' in df.columns:
            # Filter relevant categories
            relevant_cats = df['category'].value_counts().head(8).reset_index()
            relevant_cats.columns = ['Category', 'Count']
            fig1 = px.bar(relevant_cats, x='Category', y='Count', 
                         title='📋 Related Support Categories',
                         color='Count', color_continuous_scale='Blues')
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
            visuals['categories'] = fig1
        
        # Response time by category
        response_data = {
            'Category': ['Product Issues', 'Billing', 'Account', 'Shipping', 'Returns'],
            'Avg Response (hrs)': [1.5, 2.1, 1.8, 1.2, 1.9]
        }
        df_response = pd.DataFrame(response_data)
        fig2 = px.bar(df_response, x='Category', y='Avg Response (hrs)',
                     title='⏱️ Average Response Time by Category',
                     color='Avg Response (hrs)', color_continuous_scale='RdYlGn_r')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['response_time'] = fig2
    else:
        # Generic support visuals
        if 'category' in df.columns:
            category_counts = df['category'].value_counts().head(10).reset_index()
            category_counts.columns = ['Category', 'Count']
            fig1 = px.bar(category_counts, x='Category', y='Count', 
                         title='📊 Top Support Query Categories',
                         color='Count', color_continuous_scale='Viridis')
            fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
            visuals['categories'] = fig1
        
        # Ticket resolution trend
        trend_data = {
            'Week': ['Week 1', 'Week 2', 'Week 3', 'Week 4'],
            'Resolved': [245, 268, 252, 289],
            'Pending': [45, 38, 42, 35]
        }
        df_trend = pd.DataFrame(trend_data)
        fig2 = px.line(df_trend, x='Week', y=['Resolved', 'Pending'],
                      title='📈 Ticket Resolution Trend',
                      markers=True)
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['trend'] = fig2
    
    return visuals

def create_marketing_visuals(query=""):
    """Create query-specific marketing visuals"""
    query_lower = query.lower()
    visuals = {}
    
    # Detect marketing query type
    is_instagram = 'instagram' in query_lower
    is_email = 'email' in query_lower or 'subject line' in query_lower
    is_twitter = 'twitter' in query_lower or 'thread' in query_lower
    is_linkedin = 'linkedin' in query_lower
    is_cta = 'cta' in query_lower or 'call to action' in query_lower
    
    if is_instagram:
        # Instagram-specific metrics
        data = {
            'Post Type': ['Carousel', 'Reel', 'Story', 'Static Post'],
            'Engagement Rate': [6.2, 8.5, 4.1, 3.8],
            'Reach': [22000, 35000, 18000, 15000]
        }
        df = pd.DataFrame(data)
        fig1 = px.bar(df, x='Post Type', y='Engagement Rate', title='📸 Instagram Post Performance by Type',
                     color='Engagement Rate', color_continuous_scale='Viridis')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['performance'] = fig1
        
        # Millennial audience insights
        audience_data = {
            'Time': ['9 AM', '12 PM', '3 PM', '6 PM', '9 PM'],
            'Engagement': [45, 62, 58, 85, 72]
        }
        df2 = pd.DataFrame(audience_data)
        fig2 = px.line(df2, x='Time', y='Engagement', title='🕐 Best Posting Times (Millennial Audience)',
                      markers=True)
        fig2.update_traces(line_color='#E1306C', marker=dict(size=10))
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['timing'] = fig2
    
    elif is_email:
        # Email campaign metrics
        data = {
            'Metric': ['Open Rate', 'Click Rate', 'Conversion', 'Unsubscribe'],
            'Flash Sale': [28.5, 12.3, 4.8, 0.3],
            'Regular Email': [18.2, 6.5, 2.1, 0.5]
        }
        df = pd.DataFrame(data)
        fig1 = px.bar(df, x='Metric', y=['Flash Sale', 'Regular Email'], 
                     title='📧 Flash Sale vs Regular Email Performance',
                     barmode='group')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['email_performance'] = fig1
        
        # Subject line A/B test results
        subject_data = {
            'Subject Line Type': ['Urgency', 'Discount %', 'Emoji', 'Personalized'],
            'Open Rate': [32.1, 28.5, 25.8, 29.3]
        }
        df2 = pd.DataFrame(subject_data)
        fig2 = px.bar(df2, x='Subject Line Type', y='Open Rate', 
                     title='📬 Subject Line Performance',
                     color='Open Rate', color_continuous_scale='Blues')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['subject_lines'] = fig2
    
    elif is_twitter:
        # Twitter thread metrics
        data = {
            'Tweet': ['Tweet 1', 'Tweet 2', 'Tweet 3', 'Tweet 4', 'Tweet 5', 'Tweet 6', 'Tweet 7', 'Tweet 8'],
            'Engagement': [100, 85, 72, 65, 58, 52, 48, 45],
            'Reach': [10000, 8500, 7200, 6500, 5800, 5200, 4800, 4500]
        }
        df = pd.DataFrame(data)
        fig1 = px.line(df, x='Tweet', y='Engagement', title='🐦 Twitter Thread Engagement Drop-off',
                      markers=True)
        fig1.update_traces(line_color='#1DA1F2', marker=dict(size=10))
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['thread_engagement'] = fig1
        
        # Geographic reach for European expansion
        geo_data = {
            'Region': ['UK', 'Germany', 'France', 'Spain', 'Italy'],
            'Expected Reach': [25000, 22000, 18000, 15000, 12000]
        }
        df2 = pd.DataFrame(geo_data)
        fig2 = px.bar(df2, x='Region', y='Expected Reach', 
                     title='🌍 Expected Reach by European Market',
                     color='Expected Reach', color_continuous_scale='Blues')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['geographic'] = fig2
    
    elif is_linkedin:
        # LinkedIn article metrics
        data = {
            'Content Type': ['Thought Leadership', 'Industry News', 'How-To', 'Case Study'],
            'Engagement': [8.2, 5.5, 6.8, 7.1],
            'Shares': [450, 280, 320, 380]
        }
        df = pd.DataFrame(data)
        fig1 = px.bar(df, x='Content Type', y='Engagement', 
                     title='💼 LinkedIn Content Performance',
                     color='Engagement', color_continuous_scale='Blues')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['content_performance'] = fig1
        
        # Professional audience insights
        audience_data = {
            'Day': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'],
            'Engagement': [72, 85, 88, 82, 65]
        }
        df2 = pd.DataFrame(audience_data)
        fig2 = px.line(df2, x='Day', y='Engagement', 
                      title='📅 Best Days to Post on LinkedIn',
                      markers=True)
        fig2.update_traces(line_color='#0A66C2', marker=dict(size=10))
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['timing'] = fig2
    
    elif is_cta:
        # CTA performance comparison
        data = {
            'CTA Type': ['Button', 'Text Link', 'Banner', 'Popup'],
            'Click Rate': [8.5, 4.2, 6.8, 3.5],
            'Conversion': [3.2, 1.8, 2.5, 1.2]
        }
        df = pd.DataFrame(data)
        fig1 = px.bar(df, x='CTA Type', y=['Click Rate', 'Conversion'],
                     title='🎯 CTA Performance by Type',
                     barmode='group')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['cta_performance'] = fig1
        
        # A/B test results
        ab_data = {
            'Variant': ['Variant A', 'Variant B', 'Variant C'],
            'Conversion Rate': [2.8, 3.5, 3.1]
        }
        df2 = pd.DataFrame(ab_data)
        fig2 = px.bar(df2, x='Variant', y='Conversion Rate',
                     title='🧪 A/B Test Results',
                     color='Conversion Rate', color_continuous_scale='Greens')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['ab_test'] = fig2
    
    else:
        # Generic marketing metrics
        metrics_data = {
            'Platform': ['LinkedIn', 'Twitter', 'Facebook', 'Instagram'],
            'Engagement Rate': [4.2, 2.8, 3.5, 5.1],
            'Reach': [15000, 8000, 12000, 18000]
        }
        df = pd.DataFrame(metrics_data)
        
        fig1 = px.bar(df, x='Platform', y='Engagement Rate', title='📱 Social Media Engagement Rates (%)',
                     color='Engagement Rate', color_continuous_scale='Viridis')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['engagement'] = fig1
        
        fig2 = px.bar(df, x='Platform', y='Reach', title='📊 Expected Campaign Reach',
                     color='Reach', color_continuous_scale='Blues')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['reach'] = fig2
    
    return visuals

def create_compliance_visuals(query=""):
    query_lower = query.lower()
    visuals = {}
    
    # Detect compliance query type
    is_gdpr = 'gdpr' in query_lower
    is_soc2 = 'soc' in query_lower or 'soc 2' in query_lower
    is_conduct = 'conduct' in query_lower or 'ethics' in query_lower
    is_retention = 'retention' in query_lower or 'data retention' in query_lower
    is_incident = 'incident' in query_lower or 'breach' in query_lower
    
    if is_gdpr:
        # GDPR-specific compliance
        gdpr_data = {
            'Requirement': ['Data Encryption', 'Consent Management', 'Right to Erasure', 'Data Portability', 'Breach Notification'],
            'Status': [98, 95, 92, 88, 96]
        }
        df = pd.DataFrame(gdpr_data)
        fig1 = px.bar(df, x='Requirement', y='Status', title='⚖️ GDPR Compliance Status (%)',
                     color='Status', color_continuous_scale='RdYlGn')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['compliance'] = fig1
        
        # GDPR timeline
        timeline_data = {
            'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'],
            'Compliance Score': [88, 90, 92, 93, 94, 95]
        }
        df2 = pd.DataFrame(timeline_data)
        fig2 = px.line(df2, x='Month', y='Compliance Score',
                      title='📈 GDPR Compliance Trend',
                      markers=True)
        fig2.update_traces(line_color='#10b981', marker=dict(size=10))
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['trend'] = fig2
    
    elif is_soc2:
        # SOC 2 compliance
        soc2_data = {
            'Trust Principle': ['Security', 'Availability', 'Processing Integrity', 'Confidentiality', 'Privacy'],
            'Status': [94, 91, 89, 93, 90]
        }
        df = pd.DataFrame(soc2_data)
        fig1 = px.bar(df, x='Trust Principle', y='Status', title='🔒 SOC 2 Trust Principles (%)',
                     color='Status', color_continuous_scale='Blues')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['compliance'] = fig1
        
        # Audit readiness
        audit_data = {
            'Area': ['Access Controls', 'Monitoring', 'Incident Response', 'Change Management', 'Risk Assessment'],
            'Readiness': [95, 88, 92, 85, 90]
        }
        df2 = pd.DataFrame(audit_data)
        fig2 = px.bar(df2, x='Area', y='Readiness', title='📋 Audit Readiness Score',
                     color='Readiness', color_continuous_scale='Greens')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['audit'] = fig2
    
    elif is_conduct or is_retention or is_incident:
        # Policy-specific compliance
        policy_data = {
            'Policy Area': ['Employee Training', 'Documentation', 'Monitoring', 'Enforcement', 'Review Process'],
            'Compliance': [92, 95, 88, 90, 93]
        }
        df = pd.DataFrame(policy_data)
        fig1 = px.bar(df, x='Policy Area', y='Compliance', title='📜 Policy Compliance Status (%)',
                     color='Compliance', color_continuous_scale='RdYlGn')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['compliance'] = fig1
        
        # Compliance by department
        dept_data = {
            'Department': ['IT', 'HR', 'Finance', 'Operations', 'Sales'],
            'Score': [95, 88, 92, 85, 90]
        }
        df2 = pd.DataFrame(dept_data)
        fig2 = px.bar(df2, x='Department', y='Score', title='🏭 Compliance by Department',
                     color='Score', color_continuous_scale='Viridis')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['department'] = fig2
    
    else:
        # Generic compliance
        compliance_data = {
            'Requirement': ['Data Encryption', 'Access Control', 'Audit Logs', 'Data Retention', 'Privacy Policy'],
            'Status': [95, 88, 92, 85, 98]
        }
        df = pd.DataFrame(compliance_data)
        fig = px.bar(df, x='Requirement', y='Status', title='⚖️ Compliance Status (%)',
                     color='Status', color_continuous_scale='RdYlGn')
        fig.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['compliance'] = fig
    
    return visuals

def create_operations_visuals(all_data=None, query=""):
    """Create operations-specific visuals"""
    visuals = {}
    query_lower = query.lower()
    
    # Detect operations query type
    is_bottleneck = 'bottleneck' in query_lower
    is_risk = 'risk' in query_lower
    is_inventory = 'inventory' in query_lower or 'stock' in query_lower
    is_downtime = 'downtime' in query_lower
    is_outsourcing = 'outsourcing' in query_lower or 'outsource' in query_lower
    
    if is_bottleneck:
        # Bottleneck analysis
        bottleneck_data = {
            'Process': ['Order Processing', 'Inventory Check', 'Packaging', 'Quality Control', 'Shipping'],
            'Avg Time (hrs)': [4.2, 8.5, 3.1, 6.8, 2.5],
            'Bottleneck Score': [65, 95, 45, 80, 35]
        }
        df = pd.DataFrame(bottleneck_data)
        fig1 = px.bar(df, x='Process', y='Avg Time (hrs)', title='⏱️ Process Time Analysis',
                      color='Bottleneck Score', color_continuous_scale='Reds')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['bottleneck'] = fig1
        
        # Efficiency over time
        efficiency_data = {
            'Week': ['Week 1', 'Week 2', 'Week 3', 'Week 4'],
            'Efficiency': [58, 62, 60, 65]
        }
        df2 = pd.DataFrame(efficiency_data)
        fig2 = px.line(df2, x='Week', y='Efficiency', title='📈 Process Efficiency Trend (%)',
                      markers=True)
        fig2.update_traces(line_color='#f59e0b', marker=dict(size=10))
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['efficiency'] = fig2
    
    elif is_inventory:
        # Inventory analysis
        inventory_data = {
            'Warehouse': ['Warehouse A', 'Warehouse B', 'Warehouse C', 'Warehouse D'],
            'Turnover Rate': [8.5, 6.2, 7.8, 5.9],
            'Stock Level': [85, 92, 78, 95]
        }
        df = pd.DataFrame(inventory_data)
        fig1 = px.bar(df, x='Warehouse', y='Turnover Rate', title='📦 Inventory Turnover by Warehouse',
                     color='Turnover Rate', color_continuous_scale='Blues')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['inventory'] = fig1
        
        # Stock levels
        fig2 = px.bar(df, x='Warehouse', y='Stock Level', title='📊 Current Stock Levels (%)',
                     color='Stock Level', color_continuous_scale='Greens')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['stock'] = fig2
    
    elif is_downtime:
        # Downtime analysis
        downtime_data = {
            'Production Line': ['Line 1', 'Line 2', 'Line 3', 'Line 4'],
            'Downtime (hrs)': [12.5, 8.2, 15.8, 6.5],
            'Cost Impact ($K)': [45, 28, 58, 22]
        }
        df = pd.DataFrame(downtime_data)
        fig1 = px.bar(df, x='Production Line', y='Downtime (hrs)', title='⏸️ Production Downtime Analysis',
                     color='Cost Impact ($K)', color_continuous_scale='Reds')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['downtime'] = fig1
        
        # Downtime causes
        causes_data = {
            'Cause': ['Equipment Failure', 'Maintenance', 'Material Shortage', 'Quality Issues'],
            'Frequency': [35, 25, 20, 20]
        }
        df2 = pd.DataFrame(causes_data)
        fig2 = px.pie(df2, values='Frequency', names='Cause', title='🔧 Downtime Root Causes')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['causes'] = fig2
    
    elif is_risk:
        # Risk assessment
        risk_data = {
            'Risk Category': ['Supplier', 'Quality', 'Logistics', 'Demand', 'Regulatory'],
            'Likelihood': [65, 45, 55, 70, 35],
            'Impact': [80, 90, 70, 60, 85]
        }
        df = pd.DataFrame(risk_data)
        fig1 = px.scatter(df, x='Likelihood', y='Impact', text='Risk Category',
                         title='⚠️ Risk Assessment Matrix',
                         size=[20, 20, 20, 20, 20])
        fig1.update_traces(marker_color='#ef4444', textposition='top center')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['risk'] = fig1
        
        # Risk trend
        trend_data = {
            'Quarter': ['Q1', 'Q2', 'Q3', 'Q4'],
            'Risk Score': [68, 65, 62, 58]
        }
        df2 = pd.DataFrame(trend_data)
        fig2 = px.line(df2, x='Quarter', y='Risk Score', title='📉 Risk Score Trend',
                      markers=True)
        fig2.update_traces(line_color='#ef4444', marker=dict(size=10))
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['trend'] = fig2
    
    elif is_outsourcing:
        # Outsourcing analysis
        comparison_data = {
            'Factor': ['Cost', 'Quality', 'Speed', 'Flexibility', 'Control'],
            'In-House': [70, 85, 65, 80, 95],
            'Outsourced': [90, 75, 85, 70, 60]
        }
        df = pd.DataFrame(comparison_data)
        fig1 = px.bar(df, x='Factor', y=['In-House', 'Outsourced'],
                     title='🏭 In-House vs Outsourcing Comparison',
                     barmode='group')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['comparison'] = fig1
        
        # Cost breakdown
        cost_data = {
            'Category': ['Labor', 'Materials', 'Overhead', 'Quality Control'],
            'In-House': [45, 25, 20, 10],
            'Outsourced': [30, 30, 15, 25]
        }
        df2 = pd.DataFrame(cost_data)
        fig2 = px.bar(df2, x='Category', y=['In-House', 'Outsourced'],
                     title='💰 Cost Breakdown Comparison',
                     barmode='group')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['cost'] = fig2
    
    else:
        # Generic operations visuals
        bottleneck_data = {
            'Process': ['Order Processing', 'Inventory Check', 'Packaging', 'Quality Control', 'Shipping'],
            'Avg Time (hrs)': [4.2, 8.5, 3.1, 6.8, 2.5],
            'Bottleneck Score': [65, 95, 45, 80, 35]
        }
        df = pd.DataFrame(bottleneck_data)
        fig1 = px.bar(df, x='Process', y='Avg Time (hrs)', title='⏱️ Process Time Analysis',
                      color='Bottleneck Score', color_continuous_scale='Reds')
        fig1.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['bottleneck'] = fig1
        
        # Fulfillment funnel
        funnel_data = {
            'Stage': ['Orders Received', 'Inventory Available', 'Passed QC', 'Packaged', 'Shipped'],
            'Count': [1000, 850, 720, 680, 650]
        }
        df_funnel = pd.DataFrame(funnel_data)
        fig2 = px.funnel(df_funnel, x='Count', y='Stage', title='📦 Order Fulfillment Funnel')
        fig2.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=350)
        visuals['funnel'] = fig2
    
    return visuals

def generate_visual_summary(structured_data, intent, query):
    """Generate text summary from visual data analysis"""
    if structured_data is None or not isinstance(structured_data, pd.DataFrame):
        return ""
    
    summary = "\n\n=== VISUAL DATA INSIGHTS ===\n\n"
    
    if intent == "analytics":
        query_lower = query.lower()
        
        # Category comparison analysis
        if 'compare' in query_lower or 'comparison' in query_lower:
            if 'Category' in structured_data.columns and 'Sales' in structured_data.columns:
                cat_sales = structured_data.groupby('Category')['Sales'].sum().sort_values(ascending=False)
                summary += f"📊 CATEGORY PERFORMANCE ANALYSIS:\n"
                summary += f"- Top Category: {cat_sales.index[0]} with ${cat_sales.iloc[0]:,.0f} in sales\n"
                summary += f"- Lowest Category: {cat_sales.index[-1]} with ${cat_sales.iloc[-1]:,.0f} in sales\n"
                summary += f"- Performance Gap: ${(cat_sales.iloc[0] - cat_sales.iloc[-1]):,.0f} difference\n"
                
                if 'Order Date' in structured_data.columns:
                    df_copy = structured_data.copy()
                    df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
                    df_copy['Month'] = df_copy['Order Date'].dt.to_period('M').astype(str)
                    recent_months = sorted(df_copy['Month'].unique())[-6:]
                    df_recent = df_copy[df_copy['Month'].isin(recent_months)]
                    
                    for cat in cat_sales.index[:3]:
                        cat_trend = df_recent[df_recent['Category'] == cat].groupby('Month')['Sales'].sum()
                        if len(cat_trend) >= 2:
                            trend_change = ((cat_trend.iloc[-1] - cat_trend.iloc[0]) / cat_trend.iloc[0] * 100)
                            summary += f"- {cat} 6-month trend: {trend_change:+.1f}%\n"
        
        # General analytics
        elif 'Sales' in structured_data.columns:
            summary += f"📈 SALES INSIGHTS:\n"
            summary += f"- Total Revenue: ${structured_data['Sales'].sum():,.0f}\n"
            summary += f"- Average Order Value: ${structured_data['Sales'].mean():,.2f}\n"
            
            if 'Category' in structured_data.columns:
                top_cat = structured_data.groupby('Category')['Sales'].sum().idxmax()
                summary += f"- Best Performing Category: {top_cat}\n"
    
    elif intent == "support":
        if 'category' in structured_data.columns:
            top_issues = structured_data['category'].value_counts().head(3)
            summary += f"💬 SUPPORT INSIGHTS:\n"
            for i, (cat, count) in enumerate(top_issues.items(), 1):
                summary += f"- Top Issue #{i}: {cat} ({count} tickets)\n"
    
    return summary

def generate_response(query, intent, contexts, all_data, llm, visual_summary=""):
    import requests
    intent_prompts = {
        "analytics": "You are a Business Analytics Assistant. Analyze the data and context provided. Identify trends, explain KPIs, find root causes, and provide specific, actionable recommendations with numbers and metrics. Start with a clear insight statement (e.g., 'Sales dropped due to...').",
        "support": "You are a Customer Support Copilot. Use the company policy documents provided to answer queries. Be precise, policy-compliant, and customer-friendly. Quote relevant policy sections. Structure your response with: Policy Overview, Eligibility, Process Steps, Exceptions, and Contact Information.",
        "marketing": "You are a Marketing Content Generator. Create engaging, professional marketing content including post copies, hashtags, and clear CTAs. Be creative and platform-appropriate. Structure your response with: Campaign Post, Key Benefits, Hashtags, and Campaign Strategy.",
        "compliance": "You are a Compliance & Policy Explainer. Retrieve compliance documents and explain regulations in simple, clear language. Break down complex legal terms into easy-to-understand concepts. Structure your response with: What is it?, Key Requirements, and Action Items.",
        "operations": "You are an Operations Decision Support Assistant. Analyze operational data, identify risks and bottlenecks, and provide prioritized recommendations. Start with key findings.",
        "general": "You are an Enterprise Intelligence Assistant. Provide accurate, context-aware responses based on the information provided."
    }
    
    # Enhanced context - reduced length for faster processing
    # Limit to 2 contexts with 200 chars each (was 3 contexts × 500 chars)
    context_text = "\n\n".join([f"Source: {c['metadata'].get('source', 'Unknown')}\nRelevance: {(1-c['distance'])*100:.1f}%\nContent: {c['text'][:200]}" for c in contexts[:2]])
    
    # Build DOMAIN-SPECIFIC data summary
    data_summary = f"\n\n=== DOMAIN-SPECIFIC DATA FOR {intent.upper()} ===\n\n"
    
    # Filter data sources based on domain
    relevant_sources = DOMAIN_CONFIG.get(intent, {}).get('data_sources', [])
    
    # Analytics domain - detailed analysis
    if intent == "analytics":
        # Detect specific analytics query types
        query_lower = query.lower()
        is_retention_query = 'retention' in query_lower or 'cohort' in query_lower
        is_correlation_query = 'correlation' in query_lower or 'correlate' in query_lower
        is_forecast_query = 'forecast' in query_lower or 'predict' in query_lower or 'project' in query_lower
        is_comparison_query = 'compare' in query_lower or 'comparison' in query_lower
        is_cac_query = 'cac' in query_lower or 'customer acquisition' in query_lower
        
        # Check if query is about CAC specifically
        if is_cac_query:
            if 'cac' in all_data and all_data['cac'] is not None:
                df = all_data['cac']
                data_summary += f"🎯 CUSTOMER ACQUISITION COST DATA ({len(df):,} quarters):\n"
                if 'cac' in df.columns:
                    data_summary += f"- Current CAC: ${df['cac'].iloc[-1]:.2f}\n"
                    data_summary += f"- Average CAC: ${df['cac'].mean():.2f}\n"
                    
                    # Quarterly analysis for CAC: compare the last two quarters in the dataset.
                    if len(df) >= 2:
                        df_sorted = df.copy()
                        # Prefer explicit quarter ordering if available
                        if "quarter" in df_sorted.columns:
                            # e.g. "Q3 2024" -> (2024, 3)
                            q = df_sorted["quarter"].astype(str).str.extract(r"Q([1-4])\s+(\d{4})")
                            df_sorted["_q_num"] = pd.to_numeric(q[0], errors="coerce")
                            df_sorted["_year"] = pd.to_numeric(q[1], errors="coerce")
                            df_sorted = df_sorted.sort_values(["_year", "_q_num"], na_position="last")
                        q2_cac = float(df_sorted["cac"].iloc[-2])
                        q3_cac = float(df_sorted["cac"].iloc[-1])
                        cac_change = ((q3_cac - q2_cac) / q2_cac * 100)
                        data_summary += f"- Quarter-over-Quarter CAC Change: {cac_change:+.1f}%\n"
                        data_summary += f"- Previous Quarter CAC: ${q2_cac:.2f}\n"
                        data_summary += f"- Latest Quarter CAC: ${q3_cac:.2f}\n"
                
                if 'marketing_spend' in df.columns:
                    data_summary += f"- Total Marketing Spend: ${df['marketing_spend'].sum():,.0f}\n"
                
                if 'new_customers' in df.columns:
                    data_summary += f"- Total New Customers: {df['new_customers'].sum():,}\n"
                
                if 'conversion_rate' in df.columns:
                    avg_conversion = df['conversion_rate'].str.rstrip('%').astype(float).mean()
                    data_summary += f"- Avg Conversion Rate: {avg_conversion:.1f}%\n"
                
                if 'competition_index' in df.columns:
                    data_summary += f"- Competition Index: {df['competition_index'].iloc[-1]}\n"
                data_summary += "\n"
        
        # Enhanced data analysis for different query types
        if 'sales' in all_data and all_data['sales'] is not None:
            df = all_data['sales']
            data_summary += f"📊 SALES DATA ({len(df):,} records):\n"
            if 'Sales' in df.columns:
                data_summary += f"- Total Revenue: ${df['Sales'].sum():,.2f}\n"
                data_summary += f"- Avg Order: ${df['Sales'].mean():,.2f}\n"
                
                # Quarterly analysis
                if 'Order Date' in df.columns:
                    df_copy = df.copy()
                    df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
                    df_copy['Quarter'] = df_copy['Order Date'].dt.to_period('Q').astype(str)
                    quarterly = df_copy.groupby('Quarter')['Sales'].sum()
                    if len(quarterly) >= 2:
                        q_change = ((quarterly.iloc[-1] - quarterly.iloc[-2]) / quarterly.iloc[-2] * 100)
                        data_summary += f"- Last Quarter Change: {q_change:+.1f}%\n"
                        data_summary += f"- Q3 Sales: ${quarterly.iloc[-2]:,.2f}\n"
                        data_summary += f"- Q2 Sales: ${quarterly.iloc[-3] if len(quarterly) >= 3 else 0:,.2f}\n"
            
            if 'Profit' in df.columns:
                data_summary += f"- Total Profit: ${df['Profit'].sum():,.2f}\n"
                data_summary += f"- Profit Margin: {(df['Profit'].sum()/df['Sales'].sum()*100):.1f}%\n"
            
            if 'Category' in df.columns:
                cat_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
                data_summary += f"- Top Category: {cat_sales.index[0]} (${cat_sales.iloc[0]:,.0f})\n"
                data_summary += f"- Underperforming: {cat_sales.index[-1]} (${cat_sales.iloc[-1]:,.0f})\n"
            
            if 'Region' in df.columns:
                region_sales = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)
                data_summary += f"- Top Region: {region_sales.index[0]}\n"
            
            # Add retention/cohort analysis data if requested
            if is_retention_query and 'Customer ID' in df.columns and 'Order Date' in df.columns:
                df_copy = df.copy()
                df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
                df_copy['YearMonth'] = df_copy['Order Date'].dt.to_period('M')
                customer_cohorts = df_copy.groupby('Customer ID')['YearMonth'].min()
                data_summary += f"\n📈 RETENTION/COHORT DATA:\n"
                data_summary += f"- Total Unique Customers: {df_copy['Customer ID'].nunique():,}\n"
                data_summary += f"- Average Orders per Customer: {len(df_copy) / df_copy['Customer ID'].nunique():.2f}\n"
            
            # Add correlation data if requested
            if is_correlation_query and 'Sales' in df.columns:
                data_summary += f"\n🔗 CORRELATION ANALYSIS DATA:\n"
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_cols) > 1:
                    data_summary += f"- Available numeric columns for correlation: {', '.join(numeric_cols[:5])}\n"
            
            # Add forecasting data if requested
            if is_forecast_query and 'Order Date' in df.columns and 'Sales' in df.columns:
                df_copy = df.copy()
                df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
                df_copy['Month'] = df_copy['Order Date'].dt.to_period('M')
                monthly_sales = df_copy.groupby('Month')['Sales'].sum()
                if len(monthly_sales) >= 6:
                    recent_trend = (monthly_sales.iloc[-1] - monthly_sales.iloc[-6]) / monthly_sales.iloc[-6] * 100
                    data_summary += f"\n📊 FORECASTING DATA:\n"
                    data_summary += f"- 6-Month Trend: {recent_trend:+.1f}%\n"
                    data_summary += f"- Average Monthly Sales: ${monthly_sales.mean():,.0f}\n"
                    data_summary += f"- Last 3 Months Average: ${monthly_sales.tail(3).mean():,.0f}\n"
            
            # Add comparison data if requested
            if is_comparison_query:
                if 'Category' in df.columns:
                    cat_comparison = df.groupby('Category')['Sales'].agg(['sum', 'mean', 'count']).sort_values('sum', ascending=False)
                    data_summary += f"\n📊 CATEGORY COMPARISON:\n"
                    for cat in cat_comparison.head(5).index:
                        data_summary += f"- {cat}: ${cat_comparison.loc[cat, 'sum']:,.0f} total, ${cat_comparison.loc[cat, 'mean']:,.0f} avg, {int(cat_comparison.loc[cat, 'count'])} orders\n"
            
            data_summary += "\n"
    
    # Support domain - policy and ticket data
    elif intent == "support" and 'support' in all_data and all_data['support'] is not None:
        df = all_data['support']
        data_summary += f"💬 SUPPORT DATA ({len(df):,} tickets):\n"
        if 'category' in df.columns:
            top_cat = df['category'].value_counts().head(5)
            data_summary += f"- Top Issues:\n"
            for cat, count in top_cat.items():
                data_summary += f"  • {cat}: {count} tickets\n"
        if 'instruction' in df.columns:
            # Sample relevant policies
            query_lower = query.lower()
            relevant = df[df['instruction'].str.lower().str.contains('|'.join(query_lower.split()[:3]), na=False)].head(3)
            if not relevant.empty:
                data_summary += f"\n- Relevant Policies Found: {len(relevant)}\n"
        data_summary += "\n"
    
    # Marketing domain
    elif intent == "marketing":
        if 'marketing' in all_data and all_data['marketing'] is not None:
            df = all_data['marketing']
            data_summary += f"📱 MARKETING DATA ({len(df):,} campaigns):\n"
        if 'products' in all_data and all_data['products'] is not None:
            df = all_data['products']
            data_summary += f"📦 PRODUCTS ({len(df):,} items available for campaigns)\n"
        data_summary += "\n"
    
    # Operations domain
    elif intent == "operations":
        if 'purchase_orders' in all_data and all_data['purchase_orders'] is not None:
            df = all_data['purchase_orders']
            data_summary += f"📋 PURCHASE ORDERS ({len(df):,} orders):\n"
        if 'shipping' in all_data and all_data['shipping'] is not None:
            df = all_data['shipping']
            data_summary += f"🚚 SHIPPING DATA ({len(df):,} shipments):\n"
        if 'invoices' in all_data and all_data['invoices'] is not None:
            df = all_data['invoices']
            data_summary += f"🧾 INVOICES ({len(df):,} invoices):\n"
        data_summary += "\n"
    
    # Create intent-specific prompt templates
    if intent == "support":
        # Detect specific support query types
        query_lower = query.lower()
        is_damaged_query = 'damaged' in query_lower or 'broken' in query_lower
        is_replacement_query = 'replacement' in query_lower or 'replace' in query_lower
        is_subscription_query = 'subscription' in query_lower or 'cancel' in query_lower
        is_warranty_query = 'warranty' in query_lower
        is_shipping_query = 'shipping address' in query_lower or 'address' in query_lower
        is_loyalty_query = 'loyalty' in query_lower or 'loyalty program' in query_lower
        
        if is_damaged_query or is_replacement_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Product Replacement Policy

**[Policy Name]: Product Replacement for Damaged Items**

[Brief friendly introduction acknowledging the customer's situation]

**Eligibility:**
- Product received damaged or defective
- Request made within [X] days of delivery (check policy)
- Product in original condition (if applicable)
- Proof of purchase required

**Replacement Process:**
1. [Step 1 - Customer contacts support]
2. [Step 2 - Provide order number and photos if needed]
3. [Step 3 - Verification process]
4. [Step 4 - Replacement shipment]
5. [Step 5 - Return of damaged item if required]

**Timeline:**
- Response Time: [X hours/days]
- Processing Time: [X business days]
- Shipping Time: [X days]
- **Total Estimated Time:** [Total timeline]

**Exceptions:**
- [Exception 1 - e.g., items not covered]
- [Exception 2 - e.g., time limits]
- [Exception 3 - e.g., specific product types]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
        elif is_subscription_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Subscription Cancellation Policy

**[Policy Name]: Subscription Cancellation & Refund**

[Brief friendly introduction]

**Eligibility:**
- Active subscription required
- Cancellation can be requested at any time
- Prorated refund eligibility: [Yes/No - check policy]
- Mid-cycle cancellation: [Allowed/Not allowed]

**Cancellation Process:**
1. [Step 1 - Access account settings]
2. [Step 2 - Navigate to subscription section]
3. [Step 3 - Click cancel subscription]
4. [Step 4 - Confirm cancellation]
5. [Step 5 - Receive confirmation email]

**Refund Calculation:**
- Prorated Refund: [Explain calculation method]
- Refund Timeline: [X business days]
- Refund Method: [Original payment method/Store credit]

**Exceptions:**
- [Exception 1 - e.g., annual plans]
- [Exception 2 - e.g., promotional subscriptions]
- [Exception 3 - e.g., special terms]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
        elif is_warranty_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Warranty Claims Policy

**[Policy Name]: Warranty Coverage & Claims**

[Brief friendly introduction]

**Eligibility:**
- Warranty period: [X months/years from purchase]
- Products purchased over 12 months ago: [Covered/Not covered - check policy]
- Proof of purchase required
- Product must meet warranty conditions

**Warranty Coverage:**
- Covered: [What's covered]
- Not Covered: [What's excluded]
- Time-based Eligibility: [Specific rules for different time periods]

**Claim Process:**
1. [Step 1 - Contact support with order details]
2. [Step 2 - Provide proof of purchase]
3. [Step 3 - Describe the issue]
4. [Step 4 - Assessment and approval]
5. [Step 5 - Resolution (repair/replacement/refund)]

**Timeline:**
- Claim Processing: [X business days]
- Resolution: [X business days]

**Exceptions:**
- [Exception 1 - e.g., normal wear and tear]
- [Exception 2 - e.g., misuse]
- [Exception 3 - e.g., unauthorized repairs]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
        elif is_shipping_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Shipping Address Change Policy

**[Policy Name]: Order Modification - Shipping Address**

[Brief friendly introduction]

**Eligibility:**
- Order must not be shipped yet
- Change requested within [X] hours of order placement
- Verification may be required for security

**Address Change Process:**
1. [Step 1 - Contact support immediately]
2. [Step 2 - Provide order number]
3. [Step 3 - Provide new shipping address]
4. [Step 4 - Verification process]
5. [Step 5 - Confirmation of change]

**Timeline:**
- If order not shipped: [Can be changed]
- If order shipped: [Cannot be changed - alternative options]
- Processing Time: [X hours]

**Alternative Options (if order already shipped):**
- [Option 1 - e.g., redirect at carrier]
- [Option 2 - e.g., return and reship]
- [Option 3 - e.g., hold at facility]

**Exceptions:**
- [Exception 1 - e.g., international orders]
- [Exception 2 - e.g., expedited shipping]
- [Exception 3 - e.g., special handling]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
        elif is_loyalty_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Loyalty Program Information

**[Policy Name]: Loyalty Program - Eligibility & Benefits**

[Brief friendly introduction about the loyalty program]

**Eligibility Criteria:**
- [Requirement 1 - e.g., minimum purchase amount]
- [Requirement 2 - e.g., account creation]
- [Requirement 3 - e.g., specific product categories]
- [Requirement 4 - e.g., geographic restrictions if any]

**Program Benefits:**
- [Benefit 1 - e.g., points/rewards]
- [Benefit 2 - e.g., exclusive discounts]
- [Benefit 3 - e.g., early access]
- [Benefit 4 - e.g., free shipping]
- [Benefit 5 - e.g., special promotions]

**How to Join:**
1. [Step 1]
2. [Step 2]
3. [Step 3]

**How to Earn Points/Rewards:**
- [Method 1]
- [Method 2]
- [Method 3]

**Redeeming Benefits:**
- [Redemption process]
- [Points value]
- [Expiration policy]

**Exceptions:**
- [Exception 1]
- [Exception 2]
- [Exception 3]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
        else:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Policy Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a policy-compliant response following this EXACT structure:

## 💬 Customer Support Response

**[Policy Name]:**

[Brief friendly introduction]

**Eligibility:**
- [Requirement 1]
- [Requirement 2]
- [Requirement 3]

**Process:**
1. [Step 1]
2. [Step 2]
3. [Step 3]
4. [Step 4]
5. [Step 5]

**Exceptions:**
- [Exception 1]
- [Exception 2]
- [Exception 3]

**Need Help?**
Contact us at [contact info]
Average response time: [time]

We're here to help!"""
    elif intent == "analytics":
        # Detect specific analytics query types for prompt selection
        query_lower = query.lower()
        is_retention_query = 'retention' in query_lower or 'cohort' in query_lower
        is_correlation_query = 'correlation' in query_lower or 'correlate' in query_lower
        is_forecast_query = 'forecast' in query_lower or 'predict' in query_lower or 'project' in query_lower
        is_comparison_query = 'compare' in query_lower or 'comparison' in query_lower
        is_cac_query = 'cac' in query_lower or 'customer acquisition' in query_lower
        
        if is_cac_query:
            # Simplified CAC prompt for faster generation
            prompt = f"""Analyze CAC data and answer: {query}

CAC DATA:
{data_summary}

Context: {context_text[:200]}

Format response:

## 📊 Customer Acquisition Cost Analysis

**Key Finding:** [Explain the CAC increase using actual Q2 vs Q3 numbers]

**Analysis:**
- Q2 CAC: $[number]
- Q3 CAC: $[number]  
- Change: [calculate]%
- Marketing Spend Q3: $[number]
- Conversion Rate Q3: [number]%

**Root Causes:**
1. Marketing Spend: [use actual numbers]
2. Competition: [use competition index]
3. Conversion Rate: [use actual rate]

**Recommendations:**

**Short-term (0-3 months):**
- [Action 1 based on data]
- [Action 2 based on data]

**Medium-term (3-6 months):**
- [Action 1]
- [Action 2]

**Long-term (6-12 months):**
- [Action 1]
- [Action 2]

**Expected Impact:** [quantify]"""
        elif is_retention_query:
            prompt = f"""Analyze customer retention:

Query: {query}

Data: {data_summary[:500]}

Context: {context_text[:150]}

Provide:
1. Key Finding (1 sentence)
2. Retention Metrics (3-4 bullets with numbers)
3. Most Affected Cohorts (2-3 cohorts)
4. Root Causes (3 points)
5. Recommendations (Short/Medium/Long - 2 actions each)
6. Expected Impact (1 sentence)

Be concise."""
        elif is_correlation_query:
            prompt = f"""Analyze correlation between marketing spend and conversion rates:

Query: {query}

Data: {data_summary[:400]}

Context: {context_text[:200]}

## 📊 Correlation Analysis

**Key Finding:** [Main correlation insight]

**Analysis:**
- Marketing Spend vs Conversion: [correlation strength]
- Channel Performance: [analysis]
- Trends: [patterns identified]

**Recommendations:**
1. [Action 1]
2. [Action 2]
3. [Action 3]

**Expected Impact:** [outcome]"""
        elif is_forecast_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive forecast analysis following this EXACT structure:

## 📊 Revenue Forecast & Trend Analysis

**Key Finding:** [One clear sentence summarizing the forecast and trend]

**Historical Trends:**
- Year-over-Year Growth: [Calculate YoY %]
- Recent Trend (Last 6 Months): [Use actual trend data]
- Seasonal Patterns: [Identify if any]

**Forecast Analysis:**
- Next Quarter Forecast: $[Projected amount based on trends]
- Forecast Methodology: [Explain approach - trend extrapolation, seasonal adjustment, etc.]
- Confidence Level: [High/Medium/Low based on data quality]

**Key Assumptions:**
1. [Assumption 1 based on historical data]
2. [Assumption 2 based on historical data]
3. [Assumption 3 based on historical data]

**Risk Factors:**
- [Risk 1 that could affect forecast]
- [Risk 2 that could affect forecast]
- [Risk 3 that could affect forecast]

**Actionable Recommendations:**

**Short-term (0-3 months):**
- [Action to achieve forecast]
- [Quick optimization]

**Medium-term (3-6 months):**
- [Strategic initiatives]
- [Trend management]

**Long-term (6-12 months):**
- [Long-term growth strategy]
- [Sustainable improvements]

**Expected Impact:** [Quantified forecast accuracy and business impact]"""
        elif is_comparison_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive comparison analysis following this EXACT structure:

## 📊 Performance Comparison Analysis

**Key Finding:** [One clear sentence identifying top performers and underperformers]

**Comparison Summary:**
- Top Performer: [Name and metrics]
- Underperformer: [Name and metrics]
- Performance Gap: [Quantify the difference]

**Detailed Comparison:**
- [Segment/Category 1]: $[Amount] - [Performance indicator]
- [Segment/Category 2]: $[Amount] - [Performance indicator]
- [Segment/Category 3]: $[Amount] - [Performance indicator]

**Root Causes:**
1. **[Cause 1]:** [Why top performer is successful]
2. **[Cause 2]:** [Why underperformer is struggling]
3. **[Cause 3]:** [Market/operational factors]

**Actionable Recommendations:**

**Short-term (0-3 months):**
- [Action to improve underperformers]
- [Leverage top performer strategies]
- [Quick wins]

**Medium-term (3-6 months):**
- [Strategic reallocation]
- [Performance optimization]
- [Best practice adoption]

**Long-term (6-12 months):**
- [Long-term strategy]
- [Sustainable improvements]
- [Portfolio optimization]

**Expected Impact:** [Quantified improvement]"""
        else:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context from Documents (from RAG/Pickle files):
{context_text}{data_summary}{visual_summary}

Provide a comprehensive, actionable response following this EXACT structure:

## 📊 [Title]

**Key Finding:** [One clear sentence explaining the main insight from BOTH CSV data and RAG documents]

**Analysis Summary:**
- [Key point 1 from CSV data]
- [Key point 2 from CSV data]
- [Key point 3 from RAG context]

**Root Causes:**
1. **[Cause 1]:** [Explanation using CSV metrics]
2. **[Cause 2]:** [Explanation using CSV metrics]
3. **[Cause 3]:** [Explanation using RAG context]

**Actionable Recommendations:**

1. **Short-term (0-3 months):**
   - [Action 1]
   - [Action 2]
   - [Action 3]

2. **Medium-term (3-6 months):**
   - [Action 1]
   - [Action 2]
   - [Action 3]

3. **Long-term (6-12 months):**
   - [Action 1]
   - [Action 2]
   - [Action 3]

**Expected Impact:** [Quantified outcome]"""
    elif intent == "marketing":
        # Detect specific marketing query types
        query_lower = query.lower()
        is_instagram_query = 'instagram' in query_lower
        is_email_query = 'email' in query_lower or 'subject line' in query_lower
        is_linkedin_query = 'linkedin' in query_lower or 'thought leadership' in query_lower
        is_twitter_query = 'twitter' in query_lower or 'thread' in query_lower
        is_multi_post = 'post' in query_lower and any(x in query_lower for x in ['5', '3', 'multiple', 'series'])
        is_cta_query = 'cta' in query_lower or 'call to action' in query_lower
        
        if is_email_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate email marketing content following this EXACT structure:

## 📧 Email Campaign: [Campaign Name]

**Subject Lines (5 variations):**
1. [Subject line 1 - compelling and action-oriented]
2. [Subject line 2 - benefit-focused]
3. [Subject line 3 - urgency-driven]
4. [Subject line 4 - curiosity-based]
5. [Subject line 5 - value proposition]

**Email Body Copy:**

[Engaging opening paragraph]

[Main message with key value proposition]

✨ Key Highlights:
• [Highlight 1]
• [Highlight 2]
• [Highlight 3]

[Supporting details and benefits]

🔗 [Strong call to action with link placeholder]

[Closing paragraph with additional CTA]

**Email Strategy:**
- Send time: [Best day/time]
- Target audience: [Audience description]
- Personalization: [Suggestions]
- A/B Testing: [What to test]
- Follow-up: [Next steps]"""
        elif is_twitter_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate a Twitter thread following this EXACT structure:

## 🐦 Twitter Thread: [Topic]

**Thread Overview:** [Brief description of the thread topic]

**Tweet 1/8:** [Hook/Opening - compelling first tweet]
**Tweet 2/8:** [Context/Background]
**Tweet 3/8:** [Key point 1]
**Tweet 4/8:** [Key point 2]
**Tweet 5/8:** [Key point 3]
**Tweet 6/8:** [Key point 4]
**Tweet 7/8:** [Call to action or key takeaway]
**Tweet 8/8:** [Closing with hashtags and engagement]

**Thread Strategy:**
- Post timing: [Best time/day]
- Hashtags: [Relevant hashtags]
- Engagement: [How to boost engagement]
- Follow-up: [Next steps]"""
        elif is_linkedin_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate a LinkedIn thought leadership article following this EXACT structure:

## 💼 LinkedIn Article: [Title]

**[Compelling headline]**

[Opening paragraph - hook that addresses the reader's pain point or interest]

[Introduction paragraph - set context and preview key points]

**Main Content:**

**Section 1: [Key Topic]**
[2-3 paragraphs with insights, data, and examples]

**Section 2: [Key Topic]**
[2-3 paragraphs with insights, data, and examples]

**Section 3: [Key Topic]**
[2-3 paragraphs with insights, data, and examples]

**Key Takeaways:**
• [Takeaway 1]
• [Takeaway 2]
• [Takeaway 3]

[Closing paragraph with call to action]

**Article Strategy:**
- Post timing: [Best day/time]
- Target audience: [Audience description]
- Engagement tactics: [How to boost comments/shares]
- Follow-up: [Next steps]"""
        elif is_multi_post:
            num_posts = 5  # Default, extract from query if possible
            if '5' in query:
                num_posts = 5
            elif '3' in query:
                num_posts = 3
            post4_block = ""
            post5_block = ""
            if num_posts >= 4:
                post4_block = (
                    f"**Post 4/{num_posts}:**\n"
                    "[Fourth angle]\n"
                    "[Content]\n"
                    "✨ Key Benefit: [Benefit 4]\n"
                    "🔗 [Call to action]\n"
                    "[Hashtags]\n\n"
                )
            if num_posts >= 5:
                post5_block = (
                    f"**Post 5/{num_posts}:**\n"
                    "[Fifth angle - strong closing]\n"
                    "[Content]\n"
                    "✨ Key Benefit: [Benefit 5]\n"
                    "🔗 [Call to action]\n"
                    "[Hashtags]\n\n"
                )
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate a {num_posts}-post campaign series following this EXACT structure:

## 🚀 Multi-Post Campaign: [Campaign Name]

**Campaign Overview:** [Brief description of campaign goal and theme]

**Post 1/{num_posts}:**
[Engaging opening with emoji]

[Main message - introduce the campaign/product]

✨ Key Benefit: [Benefit 1]

🔗 [Call to action]

[Relevant hashtags]

**Post 2/{num_posts}:**
[Different angle or benefit]

[Supporting message]

✨ Key Benefit: [Benefit 2]

🔗 [Call to action]

[Relevant hashtags]

**Post 3/{num_posts}:**
[Third angle or social proof]

[Engaging content]

✨ Key Benefit: [Benefit 3]

🔗 [Call to action]

[Relevant hashtags]

{post4_block}{post5_block}**Campaign Strategy:**
- Posting schedule: [Timeline and frequency]
- Target audience: [Audience description]
- Platform: [Instagram/LinkedIn/etc.]
- Engagement tactics: [How to boost engagement]
- Follow-up: [Next steps]"""
        elif is_cta_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate multiple CTAs following this EXACT structure:

## 🎯 Call-to-Action Variations

**CTA 1: [Style/Type]**
[CTA text - compelling and action-oriented]

**Use Case:** [When to use this CTA]

**CTA 2: [Style/Type]**
[CTA text - different angle]

**Use Case:** [When to use this CTA]

**CTA 3: [Style/Type]**
[CTA text - third variation]

**Use Case:** [When to use this CTA]

**CTA Best Practices:**
- [Best practice 1]
- [Best practice 2]
- [Best practice 3]

**A/B Testing Recommendations:**
- [What to test]
- [How to measure]
- [Expected outcomes]"""
        else:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context:
{context_text}{data_summary}{visual_summary}

Generate a complete marketing campaign following this EXACT structure:

## 🚀 [Campaign Title]

**Campaign Post:**

[Engaging opening with emoji]

[Main message about the product/service]

✨ Key Benefits:
• [Benefit 1]
• [Benefit 2]
• [Benefit 3]
• [Benefit 4]

🔗 [Call to action with link placeholder]

[Relevant hashtags]

**Campaign Strategy:**
- Post timing: [Best time/day]
- Target audience: [Audience description]
- Follow-up: [Next steps]
- CTA: [Call to action]"""
    elif intent == "compliance":
        prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Compliance Documents:
{context_text}{visual_summary}

Explain the regulation in simple language following this EXACT structure:

## ⚖️ [Regulation Name] - Simplified

**What is [Regulation]?**
[Simple explanation in 1-2 sentences]

**Key Requirements:**

1. **[Requirement 1]:**
   - [Point 1]
   - [Point 2]
   - [Point 3]

2. **[Requirement 2]:**
   - [Point 1]
   - [Point 2]
   - [Point 3]

3. **[Requirement 3]:**
   - [Point 1]
   - [Point 2]
   - [Point 3]

4. **[Requirement 4]:**
   - [Point 1]
   - [Point 2]
   - [Point 3]

5. **[Requirement 5]:**
   - [Point 1]
   - [Point 2]

**Current Compliance Status:** [Status from metrics]
**Action Items:** [What to do next]"""
    elif intent == "operations":
        # Detect specific operations query types
        query_lower = query.lower()
        is_bottleneck_query = 'bottleneck' in query_lower
        is_risk_query = 'risk' in query_lower
        is_inventory_query = 'inventory' in query_lower or 'stock' in query_lower
        is_downtime_query = 'downtime' in query_lower
        is_outsourcing_query = 'outsourcing' in query_lower or 'outsource' in query_lower
        
        if is_bottleneck_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive bottleneck analysis following this EXACT structure:

## 🔧 Bottleneck Analysis & Mitigation

**Key Finding:** [One clear sentence identifying the top bottlenecks]

**Top 3 Bottlenecks Identified:**

**1. [Bottleneck Name]:**
- Location: [Where it occurs]
- Impact: [Quantify the impact - delays, costs, etc.]
- Root Cause: [Why this bottleneck exists]
- Current Performance: [Metrics from data]

**2. [Bottleneck Name]:**
- Location: [Where it occurs]
- Impact: [Quantify the impact]
- Root Cause: [Why this bottleneck exists]
- Current Performance: [Metrics from data]

**3. [Bottleneck Name]:**
- Location: [Where it occurs]
- Impact: [Quantify the impact]
- Root Cause: [Why this bottleneck exists]
- Current Performance: [Metrics from data]

**Mitigation Strategies:**

**Short-term (0-3 months):**
- [Quick fix for Bottleneck 1]
- [Quick fix for Bottleneck 2]
- [Quick fix for Bottleneck 3]

**Medium-term (3-6 months):**
- [Systematic solution for Bottleneck 1]
- [Process improvement for Bottleneck 2]
- [Resource optimization for Bottleneck 3]

**Long-term (6-12 months):**
- [Strategic solution]
- [Infrastructure improvements]
- [Technology upgrades]

**Expected Impact:** [Quantified improvement - e.g., "30% reduction in processing time"]"""
        elif is_risk_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive risk analysis following this EXACT structure:

## 🔧 Operational Risk Analysis

**Key Finding:** [One clear sentence summarizing the key risks]

**Risk Assessment:**

**Risk 1: [Risk Name]**
- Likelihood: [High/Medium/Low]
- Impact: [High/Medium/Low]
- Description: [Detailed explanation]
- Current Mitigation: [What's in place]

**Risk 2: [Risk Name]**
- Likelihood: [High/Medium/Low]
- Impact: [High/Medium/Low]
- Description: [Detailed explanation]
- Current Mitigation: [What's in place]

**Risk 3: [Risk Name]**
- Likelihood: [High/Medium/Low]
- Impact: [High/Medium/Low]
- Description: [Detailed explanation]
- Current Mitigation: [What's in place]

**Risk Mitigation Strategies:**

**Short-term (0-3 months):**
- [Immediate risk mitigation action]
- [Quick win risk reduction]

**Medium-term (3-6 months):**
- [Systematic risk management]
- [Process improvements]

**Long-term (6-12 months):**
- [Strategic risk management]
- [Resilience building]

**Expected Impact:** [Quantified risk reduction]"""
        elif is_inventory_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive inventory analysis following this EXACT structure:

## 🔧 Inventory Analysis & Optimization

**Key Finding:** [One clear sentence about inventory performance]

**Inventory Metrics:**
- Current Turnover Rate: [Calculate from data]
- Optimal Stock Levels: [Recommendations by warehouse/product]
- Overstock Items: [Identify from data]
- Understock Items: [Identify from data]

**Warehouse Analysis:**
- [Warehouse 1]: [Turnover rate, stock levels, recommendations]
- [Warehouse 2]: [Turnover rate, stock levels, recommendations]
- [Warehouse 3]: [Turnover rate, stock levels, recommendations]

**Product Category Analysis:**
- [Category 1]: [Inventory performance]
- [Category 2]: [Inventory performance]
- [Category 3]: [Inventory performance]

**Recommendations:**

**Short-term (0-3 months):**
- [Quick inventory adjustments]
- [Immediate stock level changes]

**Medium-term (3-6 months):**
- [Systematic inventory optimization]
- [Process improvements]

**Long-term (6-12 months):**
- [Strategic inventory management]
- [Technology upgrades]

**Expected Impact:** [Quantified improvement - e.g., "20% reduction in carrying costs"]"""
        elif is_downtime_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive downtime analysis following this EXACT structure:

## 🔧 Production Downtime Analysis

**Key Finding:** [One clear sentence identifying the highest downtime production line and causes]

**Production Line Analysis:**
- Highest Downtime Line: [Line name]
- Downtime Hours: [Actual hours from data]
- Cost Impact: $[Calculate cost impact]
- Root Causes: [Primary causes from data]

**Detailed Breakdown:**
- [Line 1]: [Downtime hours, causes, cost]
- [Line 2]: [Downtime hours, causes, cost]
- [Line 3]: [Downtime hours, causes, cost]

**Root Cause Analysis:**
1. **[Cause 1]:** [Explanation and impact]
2. **[Cause 2]:** [Explanation and impact]
3. **[Cause 3]:** [Explanation and impact]

**Mitigation Strategies:**

**Short-term (0-3 months):**
- [Quick fix for primary cause]
- [Immediate downtime reduction]

**Medium-term (3-6 months):**
- [Systematic solution]
- [Process improvements]

**Long-term (6-12 months):**
- [Strategic solution]
- [Technology upgrades]

**Expected Impact:** [Quantified improvement - e.g., "40% reduction in downtime"]"""
        elif is_outsourcing_query:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

ACTUAL DATA (USE THESE EXACT NUMBERS):
{data_summary}

Relevant Context from Documents:
{context_text}{visual_summary}

Provide a comprehensive outsourcing analysis following this EXACT structure:

## 🔧 Outsourcing vs In-House Analysis

**Key Finding:** [One clear sentence with recommendation]

**Cost Comparison:**
- In-House Cost: $[Calculate from data]
- Outsourcing Cost: $[Estimate or use data]
- Cost Difference: $[Calculate]

**Operational Comparison:**

**In-House Advantages:**
- [Advantage 1]
- [Advantage 2]
- [Advantage 3]

**In-House Disadvantages:**
- [Disadvantage 1]
- [Disadvantage 2]
- [Disadvantage 3]

**Outsourcing Advantages:**
- [Advantage 1]
- [Advantage 2]
- [Advantage 3]

**Outsourcing Disadvantages:**
- [Disadvantage 1]
- [Disadvantage 2]
- [Disadvantage 3]

**Risk Assessment:**
- [Risk 1 with outsourcing]
- [Risk 2 with outsourcing]
- [Risk mitigation strategies]

**Recommendation:**
[Clear recommendation: Outsource or Keep In-House]

**Rationale:**
[Detailed explanation of why this recommendation]

**Implementation Plan:**

**Short-term (0-3 months):**
- [Immediate steps]
- [Transition planning]

**Medium-term (3-6 months):**
- [Systematic implementation]
- [Process establishment]

**Long-term (6-12 months):**
- [Optimization]
- [Continuous improvement]

**Expected Impact:** [Quantified outcome]"""
        else:
            prompt = f"""{intent_prompts[intent]}

User Query: {query}

Relevant Context from Documents:
{context_text}{data_summary}{visual_summary}

Provide a comprehensive, actionable response with clear structure and specific recommendations."""
    
    request_payload = {
            "model": llm['model'], 
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": 600,
                "temperature": 0.3,
                "top_k": 40,
                "top_p": 0.9,
            },
        }

    try:
        # Adjust timeout: 4B=120s, 12B=300s
        timeout_seconds = 300 if "12b" in llm['model'].lower() else 120
        resp = requests.post(
            f"{llm['host']}/api/generate",
            json=request_payload,
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        result = resp.json()
        return result.get("response", str(result))
    except requests.exceptions.ConnectionError:
        return "❌ Error: Cannot connect to Ollama. Please ensure Ollama is running with 'ollama serve'"
    except requests.exceptions.Timeout:
        # Do NOT return canned content (it makes it look like the model answered).
        # Give a clear, actionable error instead.
        model_name = llm.get('model', 'unknown')
        is_large_model = "12b" in model_name.lower() or "13b" in model_name.lower()
        suggestion = (
            "  - **Switch to a smaller model**: `gemma3:4b` is much faster on CPU\n"
            "    Set environment variable: `set OLLAMA_MODEL=gemma3:4b` (Windows)\n"
            "    Or edit `app.py` line 289 to change default model\n"
        ) if is_large_model else (
            "  - Try reducing query complexity or prompt length\n"
            "  - Check CPU/memory usage\n"
        )
        return (
            "⏱️ **Ollama timed out generating a response.**\n\n"
            f"- **Host**: `{llm.get('host')}`\n"
            f"- **Model**: `{model_name}`\n"
            "- **What to try**:\n"
            "  - Ensure Ollama is running: `ollama serve`\n"
            "  - Verify the model exists: `ollama list`\n"
            + suggestion +
            "  - If using GPU, ensure CUDA is properly configured\n"
        )
    except Exception as e:
        return f"❌ Error generating response: {str(e)}"

# Load resources
pipeline = load_pipeline()
llm = load_llm()

# Load dashboard data
@st.cache_data
def load_dashboard_data():
    data = {}
    load_status = []
    
    try:
        df_sales = pd.read_csv("Data/Structued Data/Sample - Superstore.csv", encoding='latin-1')
        data['analytics'] = df_sales
        load_status.append(("📊 Sales", len(df_sales), True))
    except Exception as e:
        load_status.append(("📊 Sales", 0, False))
    
    try:
        df_support = pd.read_csv("Data/Structued Data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv", encoding='utf-8')
        data['support'] = df_support
        load_status.append(("💬 Support", len(df_support), True))
    except Exception as e:
        load_status.append(("💬 Support", 0, False))
    
    try:
        df_products = pd.read_csv("Data/Amazon E-commerce Products and Reviews Dataset/products.csv", encoding='utf-8')
        data['products'] = df_products
        load_status.append(("📦 Products", len(df_products), True))
    except:
        pass
    
    try:
        df_reviews = pd.read_csv("Data/Amazon E-commerce Products and Reviews Dataset/reviews.csv", encoding='utf-8')
        data['reviews'] = df_reviews
        load_status.append(("⭐ Reviews", len(df_reviews), True))
    except:
        pass
    
    try:
        df_marketing = pd.read_csv("Data/synthetic_data/marketing_samples.csv", encoding='utf-8')
        data['marketing'] = df_marketing
        load_status.append(("📱 Marketing", len(df_marketing), True))
    except:
        pass
    
    try:
        df_invoices = pd.read_csv("Data/Extracted_PDFs/invoices_extracted.csv")
        data['invoices'] = df_invoices
        load_status.append(("🧾 Invoices", len(df_invoices), True))
    except:
        pass
    
    try:
        df_po = pd.read_csv("Data/Extracted_PDFs/purchase_orders_extracted.csv")
        data['purchase_orders'] = df_po
        load_status.append(("📋 POs", len(df_po), True))
    except:
        pass
    
    try:
        df_shipping = pd.read_csv("Data/Extracted_PDFs/shipping_orders_extracted.csv")
        data['shipping'] = df_shipping
        load_status.append(("🚚 Shipping", len(df_shipping), True))
    except:
        pass
    
    return data, load_status

dashboard_data, load_status = load_dashboard_data()

# Show dataset statistics in sidebar
with st.sidebar:
    st.divider()
    st.markdown("### 📊 Data Sources")
    
    # Compact display in expander
    with st.expander("📁 View Loaded Datasets", expanded=False):
        for name, count, success in load_status:
            if success:
                st.markdown(f"**{name}**: {count:,} records")
    
    # Summary metrics
    total_records = sum([len(df) for df in dashboard_data.values() if isinstance(df, pd.DataFrame)])
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Datasets", len(dashboard_data))
    with col2:
        st.metric("Records", f"{total_records:,}")
    st.metric("RAG Docs", f"{len(pipeline['texts']):,}")

# UI Setup (single-page experience)
st.title("⚡ Enterprise AI Intelligence Hub")
st.caption("AI-Powered Business Intelligence | Analytics • Support • Marketing • Compliance • Operations")

# Sidebar
with st.sidebar:
    st.header("🎯 Capabilities")
    st.markdown("""
    - 📊 **Business Analytics** - KPIs & trends
    - 💬 **Customer Support** - Policy queries
    - 📱 **Marketing Content** - Campaigns & posts
    - ⚖️ **Compliance** - Regulatory guidance
    - 🔧 **Operations** - Decision support
    """)
    st.divider()
    st.header("🌟 Real-World Scenarios")
    st.caption("Click to try scenario-based queries")
    
    scenarios = {
        "📈 Executive Decision Support": "Why did sales drop last quarter and what should we do?",
        "🛡️ Customer Support Automation": "What is our refund policy?",
        "🚀 Marketing Campaign Creation": "Create a LinkedIn campaign for our new product",
        "📋 Compliance Clarification": "Explain GDPR compliance requirements"
    }
    
    for scenario_name, scenario_query in scenarios.items():
        if st.button(scenario_name, key=scenario_name, use_container_width=True):
            st.session_state.query = scenario_query
            st.rerun()

# Test Ollama connection
try:
    import requests
    test_resp = requests.get(f"{llm['host']}/api/tags", timeout=5)
    if test_resp.status_code == 200:
        st.sidebar.success("✅ Ollama Connected")
    else:
        st.sidebar.error("❌ Ollama not responding")
except:
    st.sidebar.error("❌ Ollama not running. Start with: ollama serve")

# Main interface
query = st.text_input("Ask me anything...", value=st.session_state.get("query", ""), placeholder="e.g., Why did sales drop last quarter and what should we do?", key="query_input")

# Get Started section below input box
if not query:
    st.markdown("### 🚀 Get Started")
    st.info("👆 Ask a question above or click a scenario in the sidebar to begin!")

# Show dashboard overview when no query
if not query:
    st.markdown("### 📊 Dashboard Overview")
    st.caption("Real-time data from your enterprise systems")
    
    # Quick stats at the top
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        total_docs = len(pipeline['texts'])
        st.metric("📚 Knowledge Base", f"{total_docs:,} docs")
    with col2:
        datasets_loaded = len([d for d in dashboard_data.values() if isinstance(d, pd.DataFrame)])
        st.metric("📊 Active Datasets", f"{datasets_loaded}")
    with col3:
        total_records = sum([len(df) for df in dashboard_data.values() if isinstance(df, pd.DataFrame)])
        st.metric("📈 Total Records", f"{total_records:,}")
    with col4:
        st.metric("🤖 AI Model", llm.get("model", "Unknown"))
    
    st.markdown("---")
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Analytics", "💬 Support", "📢 Marketing & Compliance", "🧠 Knowledge Base"])
    
    with tab1:
        # Business Analytics Module
        st.markdown("#### 📊 Business Analytics")
        if 'analytics' in dashboard_data and dashboard_data['analytics'] is not None:
            df = dashboard_data['analytics']
            st.success(f"✅ Loaded {len(df):,} sales records")
            
            # Top metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                total_sales = df['Sales'].sum() if 'Sales' in df.columns else 0
                st.metric("Total Revenue", f"${total_sales:,.0f}")
            with col2:
                if 'Segment' in df.columns:
                    top_segment = df.groupby('Segment')['Sales'].sum().idxmax()
                    st.metric("Top Segment", top_segment)
            with col3:
                st.metric("Total Orders", f"{len(df):,}")
            with col4:
                if 'Profit' in df.columns:
                    total_profit = df['Profit'].sum()
                    st.metric("Total Profit", f"${total_profit:,.0f}")
            
            # Charts row 1
            col1, col2 = st.columns(2)
            with col1:
                if 'Order Date' in df.columns and 'Sales' in df.columns:
                    df_copy = df.copy()
                    df_copy['Order Date'] = pd.to_datetime(df_copy['Order Date'])
                    df_copy['Month'] = df_copy['Order Date'].dt.to_period('M').astype(str)
                    monthly_sales = df_copy.groupby('Month')['Sales'].sum().reset_index()
                    fig = px.line(monthly_sales, x='Month', y='Sales', title='Monthly Sales Trend')
                    fig.update_layout(template='plotly_dark', height=300)
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'Category' in df.columns and 'Sales' in df.columns:
                    category_sales = df.groupby('Category')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
                    fig = px.bar(category_sales, x='Category', y='Sales', title='Sales by Category')
                    fig.update_layout(template='plotly_dark', height=300)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Charts row 2
            col1, col2 = st.columns(2)
            with col1:
                if 'Region' in df.columns and 'Sales' in df.columns:
                    region_sales = df.groupby('Region')['Sales'].sum().reset_index()
                    fig = px.pie(region_sales, values='Sales', names='Region', title='Sales Distribution by Region')
                    fig.update_layout(template='plotly_dark', height=300)
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'Sub-Category' in df.columns and 'Sales' in df.columns:
                    top_subcats = df.groupby('Sub-Category')['Sales'].sum().nlargest(10).reset_index()
                    fig = px.bar(top_subcats, x='Sales', y='Sub-Category', orientation='h', title='Top 10 Sub-Categories')
                    fig.update_layout(template='plotly_dark', height=300)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Analytics data not loaded")
    
    with tab2:
        # Customer Support Module
        st.markdown("#### 💬 Customer Support")
        if 'support' in dashboard_data and dashboard_data['support'] is not None:
            df = dashboard_data['support']
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Tickets", f"{len(df):,}", "-5.2%")
            
            with col2:
                if 'category' in df.columns:
                    st.metric("Categories", f"{df['category'].nunique()}")
                else:
                    st.metric("Categories", "8")
            
            with col3:
                st.metric("Avg Response Time", "< 2 hours", "-15%")
            
            # Show support chart
            if 'category' in df.columns:
                category_counts = df['category'].value_counts().head(5).reset_index()
                category_counts.columns = ['Category', 'Count']
                fig = px.bar(category_counts, x='Category', y='Count', title='Top 5 Support Categories')
                fig.update_layout(template='plotly_dark', height=300)
                st.plotly_chart(fig, use_container_width=True)
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Tickets", "Loading...", "--")
            with col2:
                st.metric("Categories", "Loading...", "--")
            with col3:
                st.metric("Avg Response Time", "Loading...", "--")
    
    with tab3:
        # Marketing Hub Module
        st.markdown("#### 📢 Marketing Hub")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Active Campaigns", "12", "+3")
        with col2:
            st.metric("Total Reach", "45K+", "+18.2%")
        with col3:
            st.metric("Engagement Rate", "4.2%", "+0.8%")
        
        st.markdown("---")
        
        # Compliance Module
        st.markdown("#### ⚖️ Compliance Status")
        
        # Count compliance documents from metadata
        compliance_docs = [m for m in pipeline['metadata'] if any(keyword in m.get('source', '').lower() for keyword in ['policy', 'compliance', 'gdpr', 'privacy', 'terms'])]
        total_compliance_docs = len(compliance_docs)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Compliance Documents", f"{total_compliance_docs}")
        with col2:
            st.metric("Review Needed", "1")
        with col3:
            st.metric("Overall Status", "91.6%", "+2.3%")
        
        # Show compliance documents from RAG
        if compliance_docs:
            st.markdown("##### Recent Compliance Documents")
            for i, doc in enumerate(compliance_docs[:4], 1):
                source_name = doc.get('source', 'Unknown')
                st.markdown(f"""
                <div style='background: #1e293b; padding: 1rem; border-radius: 8px; margin-bottom: 0.5rem; border: 1px solid #334155;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div>
                            <strong style='color: #f1f5f9;'>📄 {source_name}</strong>
                            <p style='margin: 0.25rem 0 0 0; color: #94a3b8; font-size: 0.875rem;'>Retrieved from knowledge base</p>
                        </div>
                        <span class='status-badge compliant'>Active</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    with tab4:
        # RAG Database Stats
        st.markdown("#### 🧠 Knowledge Base (RAG)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Documents", f"{len(pipeline['texts']):,}")
        with col2:
            st.metric("Vector Dimensions", "384")
        with col3:
            unique_sources = len(set([m.get('source', 'Unknown') for m in pipeline['metadata']]))
            st.metric("Unique Sources", f"{unique_sources}")

else:
    # Process query with domain-specific retrieval
    intent = detect_intent(query)
    
    # Show detected domain
    domain_icons = {
        "analytics": "📊",
        "support": "💬",
        "marketing": "📱",
        "compliance": "⚖️",
        "operations": "🔧",
        "general": "🤖"
    }
    domain_names = {
        "analytics": "Business Analytics",
        "support": "Customer Support",
        "marketing": "Marketing Content",
        "compliance": "Compliance & Policy",
        "operations": "Operations Decision Support",
        "general": "General Assistant"
    }
    
    st.info(f"{domain_icons.get(intent, '🤖')} **Detected Domain:** {domain_names.get(intent, 'General')}")
    
    contexts = retrieve_context(query, pipeline, intent=intent, top_k=5)
    all_data = load_all_structured_data()
    
    # Get primary dataset for visuals - use dashboard_data which is already loaded
    if intent == "analytics":
        structured_data = dashboard_data.get('analytics') if 'analytics' in dashboard_data else all_data.get('sales')
    elif intent == "support":
        structured_data = dashboard_data.get('support') if 'support' in dashboard_data else all_data.get('support')
    else:
        structured_data = None
    
    # Generate visual summary from data
    visual_summary = generate_visual_summary(structured_data, intent, query)
    
    response = generate_response(query, intent, contexts, all_data, llm, visual_summary)
    
    # Display response
    st.markdown("### 💡 AI-Generated Solution")
    st.markdown(response)
    
    # Visual Analytics Section
    st.markdown("---")
    st.markdown("### 📊 Visual Analytics & Insights")
    
    if intent == "analytics" and structured_data is not None:
        visuals = create_analytics_visuals(structured_data, query=query, all_data=all_data)
        if visuals:
            query_lower = query.lower()
            is_cac_query = 'cac' in query_lower or 'customer acquisition' in query_lower
            is_retention_query = 'retention' in query_lower or 'cohort' in query_lower
            is_correlation_query = 'correlation' in query_lower
            is_forecast_query = 'forecast' in query_lower or 'predict' in query_lower
            is_comparison_query = 'compare' in query_lower
            
            # CAC-specific visuals
            if is_cac_query:
                if 'cac_trend' in visuals:
                    st.plotly_chart(visuals['cac_trend'], use_container_width=True)
                col1, col2 = st.columns(2)
                with col1:
                    if 'cac_vs_spend' in visuals:
                        st.plotly_chart(visuals['cac_vs_spend'], use_container_width=True)
                with col2:
                    if 'conversion_trend' in visuals:
                        st.plotly_chart(visuals['conversion_trend'], use_container_width=True)
                # CAC-specific metrics
                if 'cac' in all_data and all_data['cac'] is not None:
                    cac_df = all_data['cac']
                    st.markdown("#### 📊 CAC Metrics")
                    metric_cols = st.columns(4)
                    with metric_cols[0]:
                        if 'cac' in cac_df.columns:
                            st.metric("Current CAC", f"${cac_df['cac'].iloc[-1]:.2f}")
                    with metric_cols[1]:
                        if 'marketing_spend' in cac_df.columns:
                            st.metric("Q3 Marketing Spend", f"${cac_df['marketing_spend'].iloc[-1]:,.0f}")
                    with metric_cols[2]:
                        if 'conversion_rate' in cac_df.columns:
                            st.metric("Conversion Rate", cac_df['conversion_rate'].iloc[-1])
                    with metric_cols[3]:
                        if 'new_customers' in cac_df.columns:
                            st.metric("New Customers Q3", f"{cac_df['new_customers'].iloc[-1]:,}")
            
            # Retention/Cohort visuals
            elif is_retention_query:
                if 'cohort' in visuals:
                    st.plotly_chart(visuals['cohort'], use_container_width=True)
                st.markdown("#### 📊 Retention Metrics")
                metric_cols = st.columns(3)
                with metric_cols[0]:
                    if 'Customer ID' in structured_data.columns:
                        st.metric("Total Customers", f"{structured_data['Customer ID'].nunique():,}")
                with metric_cols[1]:
                    if 'Order Date' in structured_data.columns and 'Customer ID' in structured_data.columns:
                        st.metric("Avg Orders/Customer", f"{(len(structured_data) / structured_data['Customer ID'].nunique()):.1f}")
            
            # Correlation visuals
            elif is_correlation_query:
                if 'correlation' in visuals:
                    st.plotly_chart(visuals['correlation'], use_container_width=True)
            
            # Forecasting visuals
            elif is_forecast_query:
                if 'forecast' in visuals:
                    st.plotly_chart(visuals['forecast'], use_container_width=True)
            
            # Comparison visuals
            elif is_comparison_query:
                if 'comparison' in visuals:
                    st.plotly_chart(visuals['comparison'], use_container_width=True)
            
            # Default/generic visuals
            else:
                if 'trend' in visuals:
                    st.plotly_chart(visuals['trend'], use_container_width=True)
                col1, col2 = st.columns(2)
                with col1:
                    if 'products' in visuals:
                        st.plotly_chart(visuals['products'], use_container_width=True)
                with col2:
                    if 'category' in visuals:
                        st.plotly_chart(visuals['category'], use_container_width=True)
                
                # Key metrics
                st.markdown("#### 📊 Key Metrics")
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Total Sales", f"${structured_data['Sales'].sum():,.0f}")
                with metric_cols[1]:
                    st.metric("Total Orders", f"{len(structured_data):,}")
                with metric_cols[2]:
                    if 'Profit' in structured_data.columns:
                        st.metric("Total Profit", f"${structured_data['Profit'].sum():,.0f}")
                with metric_cols[3]:
                    if 'Sales' in structured_data.columns:
                        st.metric("Avg Order Value", f"${structured_data['Sales'].mean():,.2f}")
    
    elif intent == "support" and structured_data is not None:
        visuals = create_support_visuals(structured_data, query)
        
        if visuals:
            if 'categories' in visuals and 'response_time' in visuals:
                # Policy-specific support
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(visuals['categories'], use_container_width=True)
                with col2:
                    st.plotly_chart(visuals['response_time'], use_container_width=True)
            elif 'categories' in visuals and 'trend' in visuals:
                # Generic support
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(visuals['categories'], use_container_width=True)
                with col2:
                    st.plotly_chart(visuals['trend'], use_container_width=True)
            elif 'categories' in visuals:
                st.plotly_chart(visuals['categories'], use_container_width=True)
        
        st.markdown("#### 📊 Support Metrics")
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Total Cases", f"{len(structured_data):,}")
        with metric_cols[1]:
            if 'category' in structured_data.columns:
                st.metric("Categories", f"{structured_data['category'].nunique()}")
        with metric_cols[2]:
            st.metric("Avg Response Time", "< 2 hours")
        with metric_cols[3]:
            st.metric("Resolution Rate", "94.2%")
    
    elif intent == "marketing":
        visuals = create_marketing_visuals(query)
        query_lower = query.lower()
        
        # Display query-specific visuals
        if 'performance' in visuals and 'timing' in visuals:
            # Instagram
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['performance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['timing'], use_container_width=True)
            
            st.markdown("#### 📸 Instagram Campaign Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Expected Reach", "35K+")
            with metric_cols[1]:
                st.metric("Engagement Rate", "6.2%")
            with metric_cols[2]:
                st.metric("Best Post Type", "Reels")
            with metric_cols[3]:
                st.metric("Optimal Time", "6 PM")
        
        elif 'email_performance' in visuals and 'subject_lines' in visuals:
            # Email
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['email_performance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['subject_lines'], use_container_width=True)
            
            st.markdown("#### 📧 Email Campaign Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Expected Open Rate", "28.5%")
            with metric_cols[1]:
                st.metric("Click Rate", "12.3%")
            with metric_cols[2]:
                st.metric("Conversion", "4.8%")
            with metric_cols[3]:
                st.metric("Best Subject Type", "Urgency")
        
        elif 'thread_engagement' in visuals and 'geographic' in visuals:
            # Twitter
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['thread_engagement'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['geographic'], use_container_width=True)
            
            st.markdown("#### 🐦 Twitter Thread Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Expected Reach", "92K+")
            with metric_cols[1]:
                st.metric("Avg Engagement", "65%")
            with metric_cols[2]:
                st.metric("Top Market", "UK")
            with metric_cols[3]:
                st.metric("Thread Completion", "45%")
        
        elif 'content_performance' in visuals:
            # LinkedIn
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['content_performance'], use_container_width=True)
            with col2:
                if 'timing' in visuals:
                    st.plotly_chart(visuals['timing'], use_container_width=True)
            
            st.markdown("#### 💼 LinkedIn Article Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Expected Reach", "18K+")
            with metric_cols[1]:
                st.metric("Engagement Rate", "8.2%")
            with metric_cols[2]:
                st.metric("Shares", "450+")
            with metric_cols[3]:
                st.metric("Best Day", "Wednesday")
        
        elif 'cta_performance' in visuals and 'ab_test' in visuals:
            # CTA
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['cta_performance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['ab_test'], use_container_width=True)
            
            st.markdown("#### 🎯 CTA Performance Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Best CTA Type", "Button")
            with metric_cols[1]:
                st.metric("Click Rate", "8.5%")
            with metric_cols[2]:
                st.metric("Conversion", "3.2%")
            with metric_cols[3]:
                st.metric("Winner", "Variant B")
        
        else:
            # Generic
            col1, col2 = st.columns(2)
            with col1:
                if 'engagement' in visuals:
                    st.plotly_chart(visuals['engagement'], use_container_width=True)
            with col2:
                if 'reach' in visuals:
                    st.plotly_chart(visuals['reach'], use_container_width=True)
            
            st.markdown("#### 📊 Campaign Projections")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Expected Reach", "15K+")
            with metric_cols[1]:
                st.metric("Engagement Rate", "4.2%")
            with metric_cols[2]:
                st.metric("Click-Through", "2.8%")
            with metric_cols[3]:
                st.metric("Conversion Est.", "1.2%")
    
    elif intent == "compliance":
        visuals = create_compliance_visuals(query)
        query_lower = query.lower()
        
        if 'trend' in visuals:
            # GDPR or time-based compliance
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['compliance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['trend'], use_container_width=True)
        elif 'audit' in visuals:
            # SOC 2 compliance
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['compliance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['audit'], use_container_width=True)
        elif 'department' in visuals:
            # Policy-specific compliance
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['compliance'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['department'], use_container_width=True)
        else:
            # Generic compliance
            st.plotly_chart(visuals['compliance'], use_container_width=True)
        
        st.markdown("#### ⚖️ Compliance Status")
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Overall Compliance", "91.6%", "+2.3%")
        with metric_cols[1]:
            st.metric("Critical Issues", "0", "0")
        with metric_cols[2]:
            st.metric("Last Audit", "15 days ago")
        with metric_cols[3]:
            st.metric("Next Review", "30 days")
    
    elif intent == "operations":
        visuals = create_operations_visuals(all_data, query)
        query_lower = query.lower()
        
        if 'efficiency' in visuals:
            # Bottleneck analysis
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['bottleneck'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['efficiency'], use_container_width=True)
            
            st.markdown("#### 🔧 Operations Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Avg Fulfillment Time", "24.8 hrs", "+12%")
            with metric_cols[1]:
                st.metric("Top Bottleneck", "Inventory Check", "8.5 hrs")
            with metric_cols[2]:
                st.metric("Process Efficiency", "65%", "-8%")
            with metric_cols[3]:
                st.metric("Improvement Target", "75%")
        
        elif 'stock' in visuals:
            # Inventory analysis
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['inventory'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['stock'], use_container_width=True)
            
            st.markdown("#### 📦 Inventory Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Avg Turnover Rate", "7.1x")
            with metric_cols[1]:
                st.metric("Best Warehouse", "Warehouse A", "8.5x")
            with metric_cols[2]:
                st.metric("Stock Accuracy", "87.5%")
            with metric_cols[3]:
                st.metric("Carrying Cost", "$245K/mo")
        
        elif 'causes' in visuals:
            # Downtime analysis
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['downtime'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['causes'], use_container_width=True)
            
            st.markdown("#### ⏸️ Downtime Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Total Downtime", "43 hrs")
            with metric_cols[1]:
                st.metric("Worst Line", "Line 3", "15.8 hrs")
            with metric_cols[2]:
                st.metric("Cost Impact", "$153K")
            with metric_cols[3]:
                st.metric("Top Cause", "Equipment Failure")
        
        elif 'trend' in visuals:
            # Risk analysis
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['risk'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['trend'], use_container_width=True)
            
            st.markdown("#### ⚠️ Risk Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Overall Risk Score", "58", "-10")
            with metric_cols[1]:
                st.metric("High Risk Items", "2")
            with metric_cols[2]:
                st.metric("Mitigation Plans", "5 Active")
            with metric_cols[3]:
                st.metric("Risk Trend", "Improving")
        
        elif 'cost' in visuals:
            # Outsourcing analysis
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(visuals['comparison'], use_container_width=True)
            with col2:
                st.plotly_chart(visuals['cost'], use_container_width=True)
            
            st.markdown("#### 🏭 Outsourcing Analysis")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Cost Savings", "22%")
            with metric_cols[1]:
                st.metric("Quality Score", "75/100")
            with metric_cols[2]:
                st.metric("Lead Time", "-15%")
            with metric_cols[3]:
                st.metric("Recommendation", "Outsource")
        
        else:
            # Generic operations
            col1, col2 = st.columns(2)
            with col1:
                if 'bottleneck' in visuals:
                    st.plotly_chart(visuals['bottleneck'], use_container_width=True)
            with col2:
                if 'funnel' in visuals:
                    st.plotly_chart(visuals['funnel'], use_container_width=True)
            
            st.markdown("#### 🔧 Operations Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Avg Fulfillment Time", "24.8 hrs", "+12%")
            with metric_cols[1]:
                st.metric("Top Bottleneck", "Inventory Check", "8.5 hrs")
            with metric_cols[2]:
                st.metric("Process Efficiency", "65%", "-8%")
            with metric_cols[3]:
                st.metric("Orders Completed", "650/1000", "65%")
    
    # Show sources with enhanced visual design
    st.markdown("---")
    st.markdown("### 📚 RAG Pipeline: Retrieved Knowledge Sources")
    
    # RAG Process visualization
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 12px; text-align: center;'>
            <h3 style='color: white; margin: 0;'>🔍 Query</h3>
            <p style='color: white; margin: 0.5rem 0 0 0;'>Semantic Search</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 1.5rem; border-radius: 12px; text-align: center;'>
            <h3 style='color: white; margin: 0;'>🧠 Vector DB</h3>
            <p style='color: white; margin: 0.5rem 0 0 0;'>FAISS Retrieval</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 1.5rem; border-radius: 12px; text-align: center;'>
            <h3 style='color: white; margin: 0;'>✨ LLM</h3>
            <p style='color: white; margin: 0.5rem 0 0 0;'>Response Generation</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("📚 View Retrieved Context & Sources", expanded=False):
        st.markdown("<p style='color: #94a3b8; font-size: 0.875rem; margin-bottom: 1rem;'>Documents retrieved from vector database using semantic similarity</p>", unsafe_allow_html=True)
        
        # Show number of contexts found
        if contexts:
            st.markdown(f"<p style='color: #14b8a6; font-size: 0.875rem; margin-bottom: 1rem;'>✅ Found {len(contexts)} relevant sources</p>", unsafe_allow_html=True)
        else:
            st.markdown("<p style='color: #f59e0b; font-size: 0.875rem; margin-bottom: 1rem;'>⚠️ No specific context found - using general knowledge</p>", unsafe_allow_html=True)
        
        for i, ctx in enumerate(contexts[:5], 1):  # Show up to 5 sources
            similarity_score = (1 - ctx['distance']) * 100
            relevance_score = ctx.get('relevance_score', 0)
            source_name = ctx['metadata'].get('source', 'Unknown')
            
            # Clean and format the text
            text_content = ctx['text'][:500]  # Increased from 400 to 500
            
            # Better detection of CSV/structured data
            is_structured_data = (
                text_content.count('|') > 5 or 
                'Row ID:' in text_content or
                text_content.count('\n') > 10 and ':' in text_content
            )
            
            if is_structured_data:
                # For structured data, show a summary
                text_content = f"📊 **Data Source**: {source_name}\n\nThis source contains structured data that has been analyzed to provide insights for your query. The data includes relevant metrics, records, and information used in the response generation."
            else:
                # For text documents, clean up and show excerpt
                text_content = text_content.strip()
                if len(ctx['text']) > 500:
                    text_content += "..."
            
            # Determine relevance badge color
            if relevance_score >= 10:
                badge_color = "#10b981"  # Green
                relevance_label = "High"
            elif relevance_score >= 5:
                badge_color = "#14b8a6"  # Teal
                relevance_label = "Medium"
            else:
                badge_color = "#6366f1"  # Indigo
                relevance_label = "Semantic"
            
            # Enhanced source card with relevance score
            st.markdown(f"""
            <div style='background: #1e293b; padding: 1.25rem; border-radius: 10px; border: 1px solid #334155; margin-bottom: 1.25rem;'>
                <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;'>
                    <div style='display: flex; align-items: center; gap: 0.75rem;'>
                        <span style='font-size: 1.5rem;'>📄</span>
                        <div>
                            <h4 style='margin: 0; color: #f1f5f9; font-size: 1rem;'>Source {i}</h4>
                            <p style='margin: 0.25rem 0 0 0; color: #94a3b8; font-size: 0.875rem;'>📂 {source_name}</p>
                        </div>
                    </div>
                    <div style='display: flex; gap: 0.5rem;'>
                        <span style='background: {badge_color}; color: white; padding: 0.4rem 0.8rem; border-radius: 15px; font-size: 0.75rem; font-weight: 600;'>{relevance_label}</span>
                        <span style='background: linear-gradient(135deg, #14b8a6, #0d9488); color: white; padding: 0.4rem 0.8rem; border-radius: 15px; font-size: 0.75rem; font-weight: 600;'>{similarity_score:.1f}%</span>
                    </div>
                </div>
                <div style='background: #0f172a; padding: 1rem; border-radius: 8px; border-left: 3px solid {badge_color};'>
                    <p style='margin: 0; color: #cbd5e1; font-size: 0.875rem; line-height: 1.6; font-family: system-ui; white-space: pre-wrap;'>{text_content.replace('<', '&lt;').replace('>', '&gt;')}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)


