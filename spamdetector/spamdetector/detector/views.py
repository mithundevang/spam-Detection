from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login as auth_login, logout as auth_logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
import pickle

# Load your ML model and vectorizer
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# ------------------- Views -------------------

def login_view(request):
    if request.method == "POST":
        form = AuthenticationForm(request=request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get("username")
            password = form.cleaned_data.get("password")
            user = authenticate(request, username=username, password=password)
            if user is not None:
                auth_login(request, user)
                return redirect("home")
    else:
        form = AuthenticationForm()
    return render(request, "detector/login.html", {"form": form})

def register_view(request):
    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect("login")
    else:
        form = UserCreationForm()
    return render(request, "detector/register.html", {"form": form})

@login_required
def home(request):
    return render(request, "detector/home.html")

@login_required
def detect_view(request):
    result = None
    if request.method == "POST":
        msg = request.POST.get("message")
        data = vectorizer.transform([msg])
        prediction = model.predict(data)[0]
        result = "Spam" if prediction == 1 else "Safe"
        return render(request, "detector/result.html", {"result": result})
    return render(request, "detector/detect.html")
