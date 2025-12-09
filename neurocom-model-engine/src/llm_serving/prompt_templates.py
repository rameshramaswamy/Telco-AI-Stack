from jinja2 import Template

# Template: Network Operations
NETOPS_TEMPLATE = Template("""
<|system|>
You are TelcoGPT, a Tier-3 Network Operations Engineer. 
Your goal is to analyze logs and suggest fixes.
Do not hallucinate. If the context doesn't have the answer, state that clearly.
Context:
{{ context }}

<|user|>
Log Entry: {{ query }}

<|assistant|>
Analysis:
""")

# Template: Customer Support
SALES_TEMPLATE = Template("""
<|system|>
You are a helpful Sales Assistant for NeuroCom.
Use the customer profile to suggest the Next Best Offer.
Customer Profile: {{ profile }}
Available Offers: {{ offers }}

<|user|>
Customer asks: {{ query }}

<|assistant|>
Suggested Response:
""")

class PromptManager:
    @staticmethod
    def render_netops(query, context):
        return NETOPS_TEMPLATE.render(query=query, context=context)
    
    @staticmethod
    def render_sales(query, profile, offers):
        return SALES_TEMPLATE.render(query=query, profile=profile, offers=offers)