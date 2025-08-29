import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Datos de ejemplo
data = {
    'Diagnostico': ['Bilateral', 'Derecho', 'Izquierdo', 'Derecho', 'Izquierdo', 'Izquierdo', 'Izquierdo',
                    'Bilateral', 'Izquierdo', 'Bilateral', 'Izquierdo', 'Bilateral', 'Bilateral', 'Derecho',
                    'Bilateral', 'Bilateral', 'Bilateral', 'Derecho', 'Izquierdo', 'Bilateral'],
    'Puntaje': [23, 23, 26, 14, 12, 32, 24, 27, 31, 32, 16, 37, 29, 27, 19, 29, 28, 31, 35, 19]
}

df = pd.DataFrame(data)

# ANOVA
modelo = ols('Puntaje ~ C(Diagnostico)', data=df).fit()
anova_resultado = sm.stats.anova_lm(modelo, typ=2)

print("Resultado ANOVA:")
print(anova_resultado)

# Verificar si hay diferencia significativa (p < 0.05)
if anova_resultado["PR(>F)"][0] < 0.05:
    print("\nSe encontraron diferencias significativas, realizando prueba de Tukey (95% IC):\n")
    tukey = pairwise_tukeyhsd(endog=df['Puntaje'],
                              groups=df['Diagnostico'],
                              alpha=0.05)
    print(tukey.summary())
else:
    print("\nNo se encontraron diferencias significativas entre los grupos.")
