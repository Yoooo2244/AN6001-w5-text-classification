
import gradio as gr
import joblib
import os

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Prediction function
def predict(headline):
    if not headline or not headline.strip():
        return "Please enter a news headline."

    X_emb = vectorizer.transform([headline])
    pred = model.predict(X_emb)

    return str(pred[0])

# Create Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        label="Enter News Headline",
        placeholder="Type a news headline here..."
    ),
    outputs=gr.Textbox(label="Predicted News Category"),
    title="News Category Classification",
    description="Enter a news headline to predict its category."
)

# Launch application on Render
port = int(os.environ.get("PORT", 7860))

iface.launch(
    server_name="0.0.0.0",
    server_port=port
)
