from django.http import JsonResponse
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .serializers import ViajeSerializer
from . import ml
import logging

def inicio(request):
    return JsonResponse({
        'servicio': 'RíoRutas ML API',
        'estado': 'disponible',
        'endpoints': {
            'modelo': '/api/modelo/',
            'predecir': '/api/predecir/ (POST)',
        },
    })

@api_view(['POST'])
def predecir(request):
    s=ViajeSerializer(data=request.data); s.is_valid(raise_exception=True)
    try:
        h=ml.predecir(s.validated_data); meta=ml.cargar()[2]
        return Response(dict(horas_estimadas=round(h,1),mae_horas=meta['mae_test'],version_modelo=meta['version']))
    except ValueError as e: return Response({'detail':str(e)},status=400)
    except Exception:
        logging.exception('Error de inferencia'); return Response({'detail':'Modelo no disponible.'},status=503)
@api_view(['GET'])
def info_modelo(request):
    try: return Response(ml.cargar()[2])
    except Exception: return Response({'detail':'Modelo no disponible.'},status=503)
