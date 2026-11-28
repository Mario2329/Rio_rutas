import os
SECRET_KEY=os.getenv('DJANGO_SECRET_KEY','solo-desarrollo-local')
DEBUG=False
ALLOWED_HOSTS=['localhost','127.0.0.1','testserver']
ROOT_URLCONF='config.urls'
DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}}
INSTALLED_APPS=['django.contrib.contenttypes','django.contrib.auth','rest_framework','corsheaders','prediccion']
MIDDLEWARE=['corsheaders.middleware.CorsMiddleware','django.middleware.common.CommonMiddleware']
CORS_ALLOWED_ORIGINS=['http://localhost:5173']
REST_FRAMEWORK={'DEFAULT_AUTHENTICATION_CLASSES':[],'DEFAULT_PERMISSION_CLASSES':['rest_framework.permissions.AllowAny']}
