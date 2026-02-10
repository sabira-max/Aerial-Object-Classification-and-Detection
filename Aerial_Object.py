import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
from PIL import Image

st.title("🕊️Aerial Object Classification🚁")
st.header("📝Instruction")
st.write("• Upload only JPG, JPEG or PNG images")
st.write("• Click **Predict** For Identification")

# ---------------- MODEL CLASS ---------------- #

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            nn.Conv2d(16,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )

        self.fc = nn.Sequential(
            nn.Linear(32*56*56,128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128,1)
        )

    def forward(self,x):
        conv = self.conv(x)
        flat = conv.view(conv.size(0),-1)
        fc = self.fc(flat)
        return fc

# ---------------- LOAD MODEL ---------------- #

@st.cache_resource
def load_model():
    model = CNN()
    model.load_state_dict(torch.load("r_best_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ---------------- TRANSFORM ---------------- #

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ---------------- UI ---------------- #

images = st.file_uploader("Upload", type=["jpg","jpeg","png"], accept_multiple_files=True)

button = st.button("Predict")

if button:
    if images:
        for image in images:

            st.image(image)

            img = Image.open(image).convert("RGB")
            img = transform(img).unsqueeze(0)

            with torch.no_grad():
                logits = model(img)
                pred = torch.sigmoid(logits)

            label = "Drone" if pred >= 0.5 else "Bird"
            confidence = pred*100 if pred >= 0.5 else (1-pred)*100
            conf = np.round(float(confidence),2)

            st.write(f"Label: {label}")
            st.write(f"Confidence Score: {conf}")
    else:
        st.write("⚠️ Upload your Images")

# ---------------- FEEDBACK ---------------- #

st.markdown("#### Rating:")
feedback = st.feedback("stars")

if feedback is not None:
    st.markdown("##### 💐Thank You for Rating✨")
