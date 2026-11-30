import streamlit as st
import pickle

# Load trained model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

# Streamlit application
st.title("📧 Spam Email Detection")

st.write("Enter your message below to check whether it is Spam or Ham.")

message = st.text_area("Enter your Email or Message")

if st.button("Check Message"):
    if message.strip():
        prediction = model.predict([message])[0]

        if prediction == 1:
            st.error("⚠️ This is a SPAM message!")
        else:
            st.success("✅ This is a HAM message!")
    else:
        st.warning("Please enter a message.")