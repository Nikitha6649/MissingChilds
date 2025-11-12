from django.contrib import admin
from django.urls import path, include
from . import views  # Make sure to import your views

urlpatterns = [
    path('', views.index, name='index'),  # Add this line for the root URL
    path('index.html', views.index, name='index'),
    path('Login.html', views.Login, name='Login'),
    path('Upload.html', views.Upload, name='Upload'),
    path('OfficialLogin', views.OfficialLogin, name='OfficialLogin'),
    path('UploadAction', views.UploadAction, name='UploadAction'),
    path('ViewUpload', views.ViewUpload, name='ViewUpload'),
]