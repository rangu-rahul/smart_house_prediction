from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.forms import UserCreationForm

class UserRegistrationForm(UserCreationForm):
    # Add email field to the form
    email = forms.EmailField(required=True)

    class Meta:
        model = User
        # These are the fields that will match your HTML inputs
        fields = ['username', 'email', 'password1', 'password2']

    # Custom validation to check if email already exists
    def clean_email(self):
        email = self.cleaned_data.get('email')
        if User.objects.filter(email=email).exists():
            raise forms.ValidationError("⚠️ This email is already registered!")
        return email