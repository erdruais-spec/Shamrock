Remarques en vrac :
# Autres remarques de Claude, à garder pour l'écriture du résumé
# 3. Le système sera-t-il assez propre sans run témoin ?

# Pour ce run, avec les modes 1 et 3, très probablement oui, et pour une raison de symétrie plus que de relaxation : le bruit résiduel est pair, tes signaux sont impairs.

# Mieux encore, ce run se diagnostique lui-même. Tu n'as pas perturbé les modes pairs, donc ã₂ et ã₄ après t₀ mesurent directement le bruit résiduel après relaxation. Si ã₂ fluctue de moins de 10⁻³ environ, tu pourras perturber le mode 2 avec ε₂ ≈ 0,01 dans un prochain run, sans run témoin.

# 4. Le run témoin : oui, c'est bien l'argument

# Le raisonnement exact est un peu plus fin que « le problème est linéaire ». On a :

# trajectoire perturbée = trajectoire de référence + ε × réponse linéaire + O(ε²).

# Il suffit d'être linéaire en ε autour de la trajectoire de référence. Peu importe que la référence elle-même oscille de façon non linéaire. La différence ã_n(perturbé) − ã_n(témoin) isole alors la réponse à ta perturbation.

# Trois réserves :

# Ce n'est pas tout à fait la réponse autour de l'équilibre. C'est la réponse autour d'une référence qui oscille, avec une erreur relative de l'ordre de l'amplitude de cette oscillation (quelques pour cent avec la respiration parasite non relaxée).
# Les deux runs doivent être identiques à la perturbation près : mêmes positions, mêmes vitesses avant perturbation, même relaxation. C'est ce que garantit le fait de passer par le même code avec eps = {}.
# Le bruit des particules peut diverger lentement entre les deux runs, car les pas de temps adaptatifs diffèrent légèrement. La soustraction est donc surtout fiable sur les premières périodes.
