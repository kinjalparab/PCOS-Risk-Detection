from __future__ import annotations

from typing import Dict, List, Tuple


def get_risk_label(probability: float) -> str:
    if probability < 0.35:
        return 'Low Risk'
    if probability < 0.70:
        return 'Moderate Risk'
    return 'High Risk'


def get_risk_color(probability: float) -> str:
    if probability < 0.35:
        return '#16a34a'
    if probability < 0.70:
        return '#d97706'
    return '#dc2626'


def build_recommendations(data: Dict[str, float | str], probability: float) -> Tuple[List[str], List[str], List[str]]:
    lifestyle: List[str] = []
    symptom_based: List[str] = []
    doctor_flags: List[str] = []

    bmi = _num(data.get('bmi'))
    cycle_len = _num(data.get('cycle_length_days'))
    exercise = _num(data.get('reg_exercise_y_n'))
    fast_food = _num(data.get('fast_food_y_n'))
    weight_gain = _num(data.get('weight_gain_y_n'))
    hair_growth = _num(data.get('hair_growth_y_n'))
    hair_loss = _num(data.get('hair_loss_y_n'))
    pimples = _num(data.get('pimples_y_n'))
    skin_dark = _num(data.get('skin_darkening_y_n'))
    cycle_type = str(data.get('cycle_r_i', '')).strip().upper()

    lifestyle.append('Follow a balanced diet with more fiber, protein, fruits, and home-cooked meals.')
    lifestyle.append('Try to stay active most days with walking, workouts, yoga, or any regular exercise.')

    if bmi and bmi >= 25:
        lifestyle.append('A gradual reduction in weight may help improve hormone balance and cycle regularity.')
    if fast_food == 1:
        lifestyle.append('Reduce junk and fast food intake because it can worsen insulin resistance and weight gain.')
    if exercise == 0:
        lifestyle.append('Low activity is a common lifestyle risk factor, so regular movement can be helpful.')

    if cycle_type == 'I' or (cycle_len and cycle_len > 35):
        symptom_based.append('Irregular or delayed periods are an important warning sign and should not be ignored.')
    if weight_gain == 1:
        symptom_based.append('Recent weight gain can be linked with hormonal imbalance and insulin resistance.')
    if hair_growth == 1:
        symptom_based.append('Excess facial or body hair may suggest higher androgen levels seen in many PCOS cases.')
    if hair_loss == 1:
        symptom_based.append('Hair fall or hair thinning can also be related to hormonal imbalance.')
    if pimples == 1:
        symptom_based.append('Persistent acne may be associated with androgen-related changes.')
    if skin_dark == 1:
        symptom_based.append('Skin darkening around neck or underarms may suggest insulin resistance.')

    if probability >= 0.70:
        doctor_flags.append('Your result is in the high-risk range, so a gynecologist consultation is strongly recommended.')
    elif probability >= 0.35:
        doctor_flags.append('Your result is in the moderate-risk range, so a medical review is a good next step if symptoms continue.')
    else:
        doctor_flags.append('Your current result is in the low-risk range, but symptoms should still be monitored.')

    if cycle_type == 'I' or (cycle_len and cycle_len > 35):
        doctor_flags.append('Show this to a doctor if your periods are frequently irregular or very delayed.')
    if hair_growth == 1 or skin_dark == 1 or pimples == 1:
        doctor_flags.append('If visible symptoms are increasing, a doctor should evaluate hormonal causes.')

    doctor_flags.append('Seek medical advice sooner if you are trying to conceive or symptoms are getting worse.')
    return lifestyle, symptom_based, doctor_flags


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
