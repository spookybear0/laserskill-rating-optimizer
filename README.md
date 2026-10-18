# Laserforce Rating Optimizer
 
<!--
Using scipy.optimize.minimize

Only optimizing model on sm5 global (non arena specific), role independent ratings (for now)

Considerations:
    * which site should we select to test initially on?
    * when we compare model predictions to actual results,
      should we consider how close the game was versus the prediction?
    * should we rate all games in the sample first, then check model accuracy?
      or should we treat the model as if it's learning in real time
    * jupyter?
    * in addition to optimizing variables for models to maximize accuracy, should
      we also try multiple models?
    * rewrite research paper showing model comparison and training
    * compare speed between models
-->