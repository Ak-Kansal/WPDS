import os, joblib, pandas as pd
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse

from django.contrib.auth import authenticate, login, logout
from .forms import URLForm
from .models import URLCheck, CustomUser
from .features import url_features
from django.contrib.auth import get_user_model

User = get_user_model()

BUNDLE_PATH = os.path.join(os.path.dirname(__file__), 'ml_model.joblib')


def register_user(request):
    if request.method == 'POST':
        first_name = request.POST['first_name']
        last_name = request.POST['last_name']
        username = request.POST['username']
        email = request.POST['email']
        password = request.POST['password']

        if CustomUser.objects.filter(username=username).exists():
            messages.error(request, "Username already taken")
        elif CustomUser.objects.filter(email=email).exists():
            messages.error(request, "Email already registered")
        else:
            user = CustomUser.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=first_name,
                last_name=last_name,
                user_type='2'   
            )
            user.save()
            messages.success(request, "Registration successful. Please log in.")
            return redirect('login')

    return render(request, 'detector/register.html')

def login_user(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('index')
        else:
            messages.error(request, "Invalid credentials")
    return render(request, 'detector/login.html')

def logout_user(request):
    logout(request)
    return redirect('login')


def _load_model():
    if not os.path.exists(BUNDLE_PATH):
        return None, None
    bundle = joblib.load(BUNDLE_PATH)
    return bundle.get('model'), bundle.get('columns')

def index(request):
    model, cols = _load_model()
    if model is None:
        messages.warning(request, "ML model not found. Run 'python train_model.py' to train and create 'detector/ml_model.joblib'.")

    if request.method == 'POST':
        form = URLForm(request.POST)
        if form.is_valid():
            url = form.cleaned_data['url']
            if model is None:
                messages.error(request, "Model missing. Please train the model first.")
                return render(request, 'detector/index.html', {'form': form})
            x = pd.DataFrame([url_features(url)])[cols]
            proba = float(model.predict_proba(x)[0,1])
            result = 'phish' if proba >= 0.5 else 'legit'
            # Save history (even for anonymous users, without linking to a user)
            check = URLCheck.objects.create(
                user=request.user if request.user.is_authenticated else None,
                url=url, score=proba, result=result
            )
            return render(request, 'detector/result.html', {
                'url': url, 'score': round(proba, 3),
                'result': 'Phishing 🚨' if result=='phish' else 'Legitimate ✅',
                'check': check
            })
    else:
        form = URLForm()
    return render(request, 'detector/index.html', {'form': form})


def history(request):
    rows = URLCheck.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'detector/history.html', {'rows': rows})

def api_check(request):
    url = request.GET.get('url') or request.POST.get('url')
    if not url:
        return JsonResponse({'error': 'url required'}, status=400)
    model, cols = _load_model()
    if model is None:
        return JsonResponse({'error': 'model not loaded'}, status=500)
    x = pd.DataFrame([url_features(url)])[cols]
    proba = float(model.predict_proba(x)[0,1])
    label = 'phish' if proba >= 0.5 else 'legit'
    return JsonResponse({'url': url, 'phish_score': proba, 'label': label})
