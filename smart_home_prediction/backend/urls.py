from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),           
    path('about/', views.about, name='about'),   
    path('register/', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    
    # Protected Pages 
    path('dashboard/', views.dashboard, name='dashboard'), 
    path('predict/', views.predict, name='predict'),
    path('emi/', views.emi_calculator, name='emi_calculator'),
    path('history/', views.history, name='history'),
]