from rest_framework import serializers
import math
class ViajeSerializer(serializers.Serializer):
    origen=serializers.CharField(max_length=60)
    destino=serializers.CharField(max_length=60)
    tipo_embarcacion=serializers.ChoiceField(choices=['lancha','rapido','ferry'])
    sentido=serializers.ChoiceField(choices=['surcada','bajada'])
    temporada=serializers.ChoiceField(choices=['creciente','vaciante'])
    distancia_km=serializers.FloatField(min_value=1,max_value=3000)
    def validate(self,data):
        if data['origen']==data['destino']: raise serializers.ValidationError('Origen y destino deben ser distintos.')
        if not math.isfinite(data['distancia_km']): raise serializers.ValidationError('Distancia inválida.')
        return data
