# StockPulse AI - Flowchart

```mermaid
flowchart TD
    A["Sales, Inventory, Delivery CSVs"] --> B["Cleaning and Features (Pandas)"]
    B --> C["ML Models: Demand and Delay Risk"]
    P["Contract PDFs"] --> R["RAG Search (FAISS)"]
    F["Fruit Photos"] --> G["CNN MobileNetV2: Fresh or Rotten"]
    C --> AG["CrewAI Agents"]
    R --> AG
    AG --> H{"Human Approval"}
    H -- Yes --> N["n8n + Gmail: Send Order"]
    H -- No --> X["Order Not Sent"]
    C --> D["Streamlit Dashboard and FastAPI"]
    G --> D
    AG --> O["PDF Report"]
```