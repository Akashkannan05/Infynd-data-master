import pandas as pd

df = pd.read_csv("/Users/kpaa/Desktop/MarketingSolutionAPI/marketing/api/cleaned_email_markating.csv")

def process_query(query: str):
    q = query.lower().strip()

    if "average ctr" in q:
        avg_ctr = df['ctr'].mean()
        return f"The average CTR is {avg_ctr:.2%}"

    elif "highest ctr" in q and "industry" in q:
        top5 = df.groupby('industry')['ctr'].mean().sort_values(ascending=False).head(5)
        return "Top 5 industries by CTR:\n" + "\n".join([f"- {i}: {v:.2%}" for i, v in top5.items()])

    elif "lowest open rate" in q:
        low = df.groupby('CampaignName')['open_rate'].mean().sort_values().head(5)
        return "Campaigns with lowest open rate:\n" + "\n".join([f"- {i}: {v:.2%}" for i, v in low.items()])

    elif "unsubscribe rate" in q:
        avg_unsub = df['unsubscribe_rate'].mean()
        return f"Average unsubscribe rate is {avg_unsub:.2%}"

    else:
        return (
            "Sorry, I couldn't understand. Try queries like:\n"
            "- 'average CTR'\n"
            "- 'top 5 industries by CTR'\n"
            "- 'lowest open rate campaigns'\n"
            "- 'average unsubscribe rate'"
        )
