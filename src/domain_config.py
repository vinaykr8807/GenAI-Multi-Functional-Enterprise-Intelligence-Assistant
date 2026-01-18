# Domain-specific configuration for RAG and data filtering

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
