# Nota metodologica - experimento inicial de autosupervision visual

Como primer experimento computacional, se utiliza una captura real de rocas obtenida mediante una camara ToF Basler Blaze. La captura esta compuesta por una imagen de intensidad, un mapa de confianza y una nube de puntos 3D.

A partir de esta escena controlada se generan multiples vistas aumentadas mediante transformaciones de iluminacion, contraste, ruido, desenfoque, polvo sintetico, recortes y oclusiones. Estas transformaciones permiten construir un conjunto de entrenamiento sin anotaciones manuales.

El objetivo del experimento es entrenar un encoder visual mediante aprendizaje contrastivo tipo SimCLR, de modo que el modelo aprenda representaciones latentes de la escena rocosa invariantes a cambios visuales no estructurales.

Este experimento no pretende validar todavia el gemelo digital hiperrealista completo ni el modulo de Emotional AI. Su funcion dentro del proyecto doctoral es establecer una primera base experimental para estudiar mecanismos de autosupervision visual en escenas mineras controladas.

La contribucion inmediata consiste en desplazar el trabajo desde imagenes aisladas de rocas hacia una escena sensorizada con intensidad, confianza y geometria 3D, sobre la cual se pueden generar vistas, condiciones visuales y datos derivados para entrenamiento auto-supervisado.
