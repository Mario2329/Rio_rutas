from unittest.mock import MagicMock, patch
from rest_framework.test import APITestCase
from prediccion import ml
class PrediccionTests(APITestCase):
    datos=dict(origen='Iquitos',destino='Requena',tipo_embarcacion='rapido',sentido='surcada',temporada='vaciante',distancia_km=160)
    def test_inicio(self):
        r=self.client.get('/',HTTP_ACCEPT='text/html')
        self.assertEqual(r.status_code,200)
        self.assertEqual(r['Content-Type'],'application/json')
        self.assertEqual(r.json()['estado'],'disponible')
        self.assertIn('/api/modelo/',r.json()['endpoints']['modelo'])
    def test_invalido(self):
        self.assertEqual(self.client.post('/api/predecir/',{},format='json').status_code,400)
    @patch('prediccion.ml.cargar',return_value=(None,None,{'version':'1.0','rutas':[]}))
    def test_modelo_abierto_en_navegador(self,cargar):
        r=self.client.get('/api/modelo/',HTTP_ACCEPT='text/html')
        self.assertEqual(r.status_code,200)
        self.assertIn('text/html',r['Content-Type'])
    @patch('prediccion.ml.cargar',return_value=(None,None,{'mae_test':1.8,'version':'1.0'}))
    @patch('prediccion.ml.predecir',return_value=11.5)
    def test_contrato(self,p,c):
        r=self.client.post('/api/predecir/',self.datos,format='json'); self.assertEqual(r.status_code,200); self.assertEqual(r.data['horas_estimadas'],11.5)
    def test_normaliza_ruta_sin_importar_mayusculas(self):
        modelo=MagicMock(); modelo.predict.return_value=[[4.2]]
        prep=MagicMock(); prep.transform.return_value=[[0.0]]
        meta={'mae_test':0.8,'version':'1.0','rutas':[['Iquitos','Nauta']]}
        with patch('prediccion.ml.cargar',return_value=(modelo,prep,meta)):
            h=ml.predecir({**self.datos,'origen':'iquitos','destino':' nauta '})
        self.assertEqual(h,4.2)
        df_pasado=prep.transform.call_args[0][0]
        self.assertEqual(df_pasado.iloc[0]['origen'],'Iquitos')
        self.assertEqual(df_pasado.iloc[0]['destino'],'Nauta')
