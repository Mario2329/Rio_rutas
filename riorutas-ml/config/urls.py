from django.urls import path
from prediccion import views
urlpatterns=[path('api/predecir/',views.predecir),path('api/modelo/',views.info_modelo)]
