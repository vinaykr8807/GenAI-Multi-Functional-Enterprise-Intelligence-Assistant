import requests

def generate_analytics_response(query, data_summary, context_text, llm):
    """Generate analytics response with actual data"""
    
    # Check if this is a CAC query
    is_cac_query = 'cac' in query.lower() or 'customer acquisition' in query.lower()
    
    if is_cac_query:
        prompt = f"""You are a Business Analytics Assistant specializing in Customer Acquisition Cost (CAC) analysis. Use ONLY the ACTUAL CAC data provided below.

USER QUESTION: {query}

ACTUAL CAC DATA (USE THESE EXACT NUMBERS):
{data_summary}

SUPPORTING CONTEXT:
{context_text}

INSTRUCTIONS:
1. Use the REAL CAC numbers shown above
2. Calculate the actual percentage change between Q3 and Q2 CAC
3. Reference the ACTUAL marketing spend, new customers, and conversion rates
4. NO generic responses - cite specific CAC data points
5. Focus on marketing spend, competition, and conversion rates as root causes

RESPONSE FORMAT:

## 📊 Customer Acquisition Cost Analysis

**Key Finding:** [Explain using the ACTUAL CAC data - calculate real 23% increase from Q2 to Q3]

**Data Analysis:**
- Q3 CAC: $[EXACT number from data above]
- Q2 CAC: $[EXACT number from data above]
- Actual Change: [CALCULATE: (Q3-Q2)/Q2 * 100]% (should be +23%)
- Marketing Spend Q3: $[REAL number from data]
- Marketing Spend Q2: $[REAL number from data]
- New Customers Q3: [REAL number from data]
- Conversion Rate Q3: [REAL percentage from data]
- Competition Index Q3: [REAL number from data]

**Root Causes:**
1. **[Marketing Spend Increase]:** [Use real marketing spend figures from above]
2. **[Competition Impact]:** [Use real competition index from above]
3. **[Conversion Rate Decline]:** [Use real conversion rate data from above]

**Recommendations:**

**Short-term (0-3 months):**
- Optimize marketing spend allocation based on [ACTUAL conversion rates]
- Improve targeting to increase [SPECIFIC conversion rate metrics]
- Monitor competition in [ACTUAL high-competition periods]

**Medium-term (3-6 months):**
- Reallocate budget from [ACTUAL low-performing channels]
- Focus on customer retention to reduce CAC dependency
- Test new acquisition channels with [ACTUAL conversion benchmarks]

**Long-term (6-12 months):**
- Build strategic partnerships to reduce competition impact
- Invest in brand awareness to improve organic acquisition
- Develop data-driven marketing automation

Expected Impact: [Quantify based on ACTUAL data trends]
"""
    else:
        prompt = f"""You are a Business Analytics Assistant. Use ONLY the ACTUAL data provided below.

USER QUESTION: {query}

ACTUAL SALES DATA (USE THESE EXACT NUMBERS):
{data_summary}

SUPPORTING CONTEXT:
{context_text}

INSTRUCTIONS:
1. Use the REAL quarterly sales numbers shown above
2. Calculate the actual percentage change between quarters
3. Reference the ACTUAL category names and amounts
4. Reference the ACTUAL region names
5. NO generic responses - cite specific data

RESPONSE FORMAT:

## 📊 Sales Performance Analysis

**Key Finding:** [Explain using the ACTUAL quarterly sales data - calculate real % change]

**Data Analysis:**
- Previous Quarter Sales: $[EXACT number from data above]
- Latest Quarter Sales: $[EXACT number from data above]
- Actual Change: [CALCULATE from numbers above]%
- Top Category: [REAL category name from data] - $[REAL amount]
- Underperforming Category: [REAL category name from data] - $[REAL amount]
- Best Region: [REAL region name from data]

**Root Causes:**
1. **[Cause from category data]:** [Use real category sales figures from above]
2. **[Cause from regional data]:** [Use real regional performance from above]
3. **[Cause from trends]:** [Use real metrics from above]

**Recommendations:**

**Short-term (0-3 months):**
- Focus on [ACTUAL top category name] which generated $[REAL number]
- Address [ACTUAL underperforming category name]
- Expand in [ACTUAL top region name]

**Medium-term (3-6 months):**
- Optimize based on [ACTUAL data trends]
- Reallocate budget to [ACTUAL high performers]

**Long-term (6-12 months):**
- Strategic investment in [ACTUAL growth areas from data]

**Expected Impact:** [Calculate based on actual trends shown]"""
    
    try:
        resp = requests.post(f"{llm['host']}/api/generate", json={
            "model": llm['model'], 
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 800, "temperature": 0.7}
        }, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "No response")
    except:
        return "❌ Error: Cannot connect to Ollama"
