# Proyecto Elo Fútbol

Este proyecto utiliza Python con las librerías trueskill y pandas para análisis de datos.

## Configuración del Entorno

1. Instalar uv (si no está instalado):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Crear y activar el entorno virtual (recomendado Python 3.11 para evitar builds de matplotlib):
```bash
uv venv --python 3.11
source .venv/bin/activate  # En Linux/Mac
# o
.venv\Scripts\activate  # En Windows
```

3. Instalar dependencias (`requirements.txt` es el lock completo, generado desde `requirements.in`):
```bash
uv pip install -r requirements.txt
```

## Uso

### Configuración

1. Crea tu archivo de configuración copiando el ejemplo:
```bash
cp config.example.json config.json
```

2. Edita `config.json` con tus preferencias:
   - **jugadores_disponibles**: Lista de jugadores disponibles para el próximo partido
   - **restricciones_mismo_equipo**: Grupos de jugadores que deben jugar juntos (opcional)
   - **restricciones_distinto_equipo**: Grupos de jugadores que deben estar en equipos diferentes (opcional)
   - **jugadores_por_equipo**: Número de jugadores por equipo
   - **min_partidos_ranking**: Mínimo de partidos para aparecer en el ranking
   - **historial_path**: Ruta al archivo CSV con el historial de partidos

Ejemplo de `config.json`:
```json
{
  "jugadores_disponibles": ["Franco", "Walter", "Fede", ...],
  "restricciones_mismo_equipo": [["Franco", "Walter"]],
  "restricciones_distinto_equipo": [["Franco", "Hernán"]],
  "jugadores_por_equipo": 8,
  "min_partidos_ranking": 5,
  "historial_path": "data.csv"
}
```

### Ejecutar el calculador

```bash
uv run elo_calculator.py
```

El script:
1. Cargará la configuración desde `config.json`
2. Mostrará el ranking actual de jugadores
3. Generará equipos balanceados respetando las restricciones configuradas
4. Mostrará la calidad del partido propuesto

### Dashboard Streamlit

```bash
uv run streamlit run streamlit_app.py
```

### Equipos y resultados desde la app

Flujo de la semana, todo desde el celular y sin commits a mano:

1. **Partido → ¿Quiénes juegan?**: elegís jugadores (`Seleccionar a todos`; la X del selector limpia), **Generar equipos**, revisás la
   fecha (por defecto el lunes más cercano hacia adelante; editable) y tocás **Confirmar y copiar**.
   Eso guarda los equipos como *partido pendiente* (`pendiente.json`) y muestra el texto para pegar en WhatsApp.
2. Después del partido, cualquiera abre la app: arriba aparece el banner **Partido pendiente** con
   **Equipo A / Equipo B / Empate**. Se toca el ganador, se confirma ("¿Seguro?") y el partido pasa a `data.csv`.
   **No se jugó, descartar** borra el pendiente. No pide contraseña.
3. **Stats → Editar / borrar** corrige o borra partidos viejos. **Cargar un partido a mano** (pegando el
   mensaje de WhatsApp o eligiendo jugadores) queda como rescate si no se confirmaron equipos.

Si hay `admin_password` en los secrets, solo los formularios de rescate y de editar/borrar piden clave.
Los mensajes con `Equipo A/B`, `Equipo 1/2` o `Clara/Oscura` se entienden igual.

En Streamlit Cloud el disco se borra en cada reinicio, así que cada cambio se guarda como un commit
directo a la rama configurada (`data.csv` y `pendiente.json`; queda el historial y se puede revertir).
Configuración, una sola vez:

1. En GitHub, con la cuenta dueña del repo → Settings → Developer settings → Fine-grained tokens:
   token con acceso solo a este repo y permiso **Contents: Read and write**.
2. En Streamlit Cloud → la app → Settings → Secrets, pegar el contenido de
   `.streamlit/secrets.example.toml` con el token.

Sin `[github]` en los secrets: en uso local los cambios se escriben en `data.csv` y `pendiente.json` de esta
máquina; en Cloud la app queda en **solo lectura** (con aviso), porque el disco se borra. Si GitHub falla
(token vencido, repo mal configurado), muestra el `data.csv` del repo y bloquea guardar.

### Tests

```bash
uv pip install pytest
uv run pytest tests
```

## Estabilidad

- Producción (Streamlit Cloud) corre **Python 3.11**; Cloud no permite cambiarlo sin recrear la app. El CI usa la misma versión.
- Python 3.13 no instala: `pyarrow==15.0.2` no tiene wheel para esa versión.
- Actualizar dependencias: editar `requirements.in`, regenerar el lock y correr los tests:
  ```bash
  uv pip compile requirements.in --python-version 3.11 -o requirements.txt
  uv pip install -r requirements.txt pytest && uv run pytest tests
  ```
- El CI (`.github/workflows/ci.yml`) corre los tests en cada PR y push a `main`; incluye una validación de `data.csv` y un smoke test de la app.
- El token fine-grained de GitHub vence: **vence: ____**. Al vencer, la app sigue leyendo pero falla al guardar partidos (supuesto, no probado). Renovarlo en GitHub (Settings → Developer settings → Fine-grained tokens) y pegar el nuevo en Streamlit Cloud → Settings → Secrets.
- La app se duerme tras 12 h sin visitas; la primera visita la despierta (tarda un rato).

## Características

- **Sistema de rating TrueSkill**: Calcula el nivel de cada jugador basándose en el historial
- **Equipos balanceados**: Crea equipos equilibrados para partidos competitivos
- **Restricciones**: Permite especificar jugadores que deben jugar juntos
- **Historial de partidos**: Actualiza automáticamente los ratings según los resultados 
