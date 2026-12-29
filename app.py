from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
from io import BytesIO
from datetime import datetime
import os
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# PDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from xml.sax.saxutils import escape

st.set_page_config(page_title="Agricalture Ai Assistant | Smart Agriculture", page_icon="🌿", layout="wide")
BIGHA = 33

# ---------------------------- ONTOLOGY ----------------------------
class KnowledgeEntity: pass
class Soil(KnowledgeEntity): traits = ""
class LoamySoil(Soil): name="Loamy"; traits="Balanced drainage and fertility"
class ClaySoil(Soil): name="Clay"; traits="Holds water and drains slowly"
class SandySoil(Soil): name="Sandy"; traits="Drains quickly and may lose nutrients"
class AlluvialSoil(Soil): name="Alluvial"; traits="River-deposited soil, often fertile"
class Fertilizer(KnowledgeEntity): supplies=""
class Urea(Fertilizer): name="Urea"; supplies="Nitrogen"
class TSP(Fertilizer): name="TSP"; supplies="Phosphorus"
class MoP(Fertilizer): name="MoP"; supplies="Potassium"
class Gypsum(Fertilizer): name="Gypsum"; supplies="Sulphur"
class CropType(KnowledgeEntity): requires={}; grows_in=(); season=""
class Rice(CropType): category="Rice"
class WheatCrop(CropType): category="Wheat"
class Vegetable(CropType): category="Vegetables"

def dose(u,t,m,g): return {Urea:u,TSP:t,MoP:m,Gypsum:g}
class AmanRice(Rice):
    name="Aman Rice"; season="Kharif"; grows_in=(ClaySoil,LoamySoil,AlluvialSoil); requires=dose(.80,.25,.42,.27)
class BoroRice(Rice):
    name="Boro Rice"; season="Rabi"; grows_in=(ClaySoil,LoamySoil,AlluvialSoil); requires=dose(1.20,.40,.65,.45)
class Wheat(WheatCrop):
    name="Wheat"; season="Rabi"; grows_in=(LoamySoil,AlluvialSoil); requires=dose(.90,.60,.40,.45)
class Potato(Vegetable):
    name="Potato"; season="Rabi"; grows_in=(LoamySoil,SandySoil,AlluvialSoil); requires=dose(1.30,.60,1.00,.50)
class Tomato(Vegetable):
    name="Tomato"; season="Rabi"; grows_in=(LoamySoil,AlluvialSoil); requires=dose(2.20,1.80,1.00,.40)
class Brinjal(Vegetable):
    name="Brinjal"; season="Kharif/Rabi"; grows_in=(LoamySoil,SandySoil,AlluvialSoil); requires=dose(1.50,.60,1.00,.40)

SOILS={c.name:c for c in Soil.__subclasses__()}
CROPS={c.name:c for group in (Rice,WheatCrop,Vegetable) for c in group.__subclasses__()}

@dataclass
class Farmer:
    name:str; district:str; land_size_decimal:float
@dataclass
class Land:
    soil_type:str; moisture:int; ph_level:float; is_heavy_rain_forecasted:bool
    nitrogen:str; water:str; n_value:float=0; p_value:float=0; k_value:float=0
@dataclass
class Crop:
    name:str; category:str; growth_stage:str; symptoms:list=field(default_factory=list)

def ph_class(p): return "Acidic" if p<5.5 else "Alkaline" if p>7.5 else "Suitable"
def moisture_class(m): return "Dry" if m<30 else "Wet" if m>70 else "Moist"

# ---------------------------- FORWARD CHAINING ----------------------------
@dataclass
class Rule:
    id:str; kind:str; card:str; if_text:str; then_text:str; condition:Callable
    priority:int=10; adds:dict=field(default_factory=dict); overrides:tuple=()

def when(**tests):
    def check(facts):
        for key,test in tests.items():
            value=facts.get(key)
            ok=test(value) if callable(test) else value in test if isinstance(test,tuple) else value==test
            if not ok: return False
        return True
    check.keys=tuple(tests)
    return check

def forward_chain(rules,facts):
    facts=dict(facts); fired=set(); blocked={}; trace=[]
    while True:
        ready=[r for r in rules if r.id not in fired and r.id not in blocked and r.condition(facts)]
        if not ready: return facts,trace,blocked
        rule=max(ready,key=lambda item:item.priority)
        matched={key:facts.get(key) for key in rule.condition.keys}
        facts.update(rule.adds); fired.add(rule.id)
        for target in rule.overrides: blocked.setdefault(target,rule.id)
        trace.append((rule,matched))

FIELD=("Planting","Irrigation"); RICE=("Aman Rice","Boro Rice")
VEG=("Potato","Tomato","Brinjal")
R=Rule
RULES=[
    R("F01","Derivation","Facts","soil pH < 5.5","soil is acidic",when(ph=lambda p:p<5.5),100,{"acidic":True}),
    R("F02","Derivation","Facts","moisture < 30%","soil is dry",when(moisture=lambda m:m<30),100,{"dry":True}),
    R("F03","Derivation","Facts","heavy rain AND soil is Clay","waterlogging risk",when(rain=True,soil="Clay"),100,{"waterlog":True}),
    R("E01","Exception","Fertilizer","heavy rain AND event is Planting/Irrigation","Postpone Urea until the rain has passed",when(rain=True,event=FIELD),90,{"urea_factor":0},("D01","E02")),
    R("E02","Exception","Fertilizer","nitrogen High AND event is Planting/Irrigation","Reduce this Urea split by 50%",when(nitrogen="High",event=FIELD),80,{"urea_factor":.5},("D01",)),
    R("E03","Exception","Irrigation","heavy rain AND event is Planting/Irrigation","Do not irrigate; clear drainage channels",when(rain=True,event=FIELD),90,{},("D03","I01","I02","I03","I04")),
    R("D01","Default","Fertilizer","Planting OR Irrigation at Vegetative stage","Apply one standard Urea split (1/3 of season total)",when(urea_due=True),50,{"urea_factor":1}),
    R("D02","Default","Fertilizer","event is Planting","Apply basal TSP, MoP and Gypsum during land preparation",when(event="Planting"),50,{"basal":True}),
    R("D03","Default","Irrigation","event is Planting/Irrigation","Give light irrigation only as needed",when(event=FIELD),10),
    R("S01","Standard","Fertilizer","acidic soil AND Planting","Consider dolomite lime after soil-test confirmation",when(acidic=True,event="Planting"),40),
    R("I01","Standard","Irrigation","rice AND Irrigation","Use Alternate Wetting and Drying; protect flowering stage",when(crop=RICE,event="Irrigation"),40,{},("D03",)),
    R("I02","Standard","Irrigation","Wheat AND Irrigation","Irrigate at crown root initiation, booting and grain filling",when(crop="Wheat",event="Irrigation"),40,{},("D03",)),
    R("I03","Standard","Irrigation","vegetable AND Irrigation","Use light furrow irrigation; avoid wetting plant base",when(crop=VEG,event="Irrigation"),40,{},("D03",)),
    R("I04","Standard","Irrigation","dry soil AND field event","Soil is dry: assess and irrigate promptly",when(dry=True,event=FIELD),45),
    R("I05","Standard","Irrigation","waterlogging risk","Open field drains before heavy rain",when(waterlog=True),45),
    R("H01","Standard","Irrigation","Harvesting","Stop irrigation and allow field to dry appropriately",when(event="Harvesting"),40),
    R("H02","Standard","Crop","Harvesting AND heavy rain","Harvest mature crop promptly and store dry",when(event="Harvesting",rain=True),40),
    R("S02","Standard","Fertilizer","Sandy soil AND Planting","Split MoP application to reduce nutrient loss",when(soil="Sandy",event="Planting"),40,{"mop_factor":.5}),
    R("S03","Standard","Fertilizer","alkaline soil AND Planting","Add organic matter and test for micronutrient deficiency",when(ph=lambda p:p>7.5,event="Planting"),40),
    R("C01","Standard","Crop","Kharif, medium/high water, suitable soil","Suitable: Aman Rice",when(season="Kharif",water=("Medium","High"),soil=("Clay","Loamy","Alluvial")),30),
    R("C02","Standard","Crop","Rabi, high water, suitable soil","Suitable: Boro Rice",when(season="Rabi",water="High",soil=("Clay","Loamy","Alluvial")),30),
    R("C03","Standard","Crop","Rabi, low/medium water, Loamy/Alluvial","Suitable: Wheat",when(season="Rabi",water=("Low","Medium"),soil=("Loamy","Alluvial")),30),
    R("C04","Standard","Crop","Rabi, medium/high water, suitable soil","Suitable: Potato; also Tomato on Loamy/Alluvial",when(season="Rabi",water=("Medium","High"),soil=("Loamy","Sandy","Alluvial")),30),
    R("C05","Standard","Crop","Kharif, low/medium water, suitable soil","Suitable: Brinjal on raised, well-drained beds",when(season="Kharif",water=("Low","Medium"),soil=("Loamy","Sandy","Alluvial")),30)
]
DISEASES=[
    ("P01",RICE,"Rice blast",("Diamond-shaped leaf spots","Neck rot"),"Stop excess nitrogen and seek local extension advice on approved control."),
    ("P02",RICE,"Bacterial leaf blight",("Yellow drying leaf margins","Wilting seedlings"),"Improve drainage and seek extension advice; avoid unnecessary nitrogen."),
    ("P03",("Wheat",),"Wheat blast",("Bleached spikes","Shrivelled grain"),"Contact an extension officer promptly."),
    ("P04",("Potato","Tomato"),"Late blight",("Water-soaked dark patches","White mould under leaves"),"Isolate affected plant material and consult an extension officer."),
    ("P05",("Tomato",),"Tomato leaf curl virus",("Curled leaves","Stunted growth"),"Remove infected plants safely and seek advice on vector management."),
    ("P06",("Brinjal",),"Shoot and fruit borer",("Wilted shoot tips","Holes in fruit"),"Remove damaged parts and seek integrated pest-management advice."),
    ("P07",RICE,"Sheath blight",("Oval lesions on leaf sheath","Lesions spreading upward"),"Avoid dense planting and excess nitrogen; seek approved treatment."),
    ("P08",("Wheat",),"Wheat leaf rust",("Orange-brown powdery pustules","Early leaf drying"),"Seek local advice on resistant varieties and approved management."),
    ("P09",("Potato","Tomato"),"Early blight",("Brown concentric ring spots","Lower leaves yellowing"),"Remove affected leaves and seek extension advice."),
    ("P10",("Tomato","Brinjal"),"Bacterial wilt",("Sudden wilting while green","Milky ooze from cut stem"),"Remove affected plants and discuss crop rotation with an extension officer.")
]
for pid,crops,disease,signs,remedy in DISEASES:
    RULES.append(R(pid,"Disease","Disease",f"crop in {crops}; symptoms match",f"{disease}. {remedy}",
                   when(crop=crops,symptoms=lambda s, signs=signs:bool(set(s)&set(signs))),20))

def consult(farmer,land,crop,season,event):
    facts=dict(crop=crop.name,stage=crop.growth_stage,symptoms=crop.symptoms,soil=land.soil_type,
               moisture=land.moisture,ph=land.ph_level,rain=land.is_heavy_rain_forecasted,nitrogen=land.nitrogen,
               water=land.water,season=season,event=event,
               urea_due=(event=="Planting" or (event=="Irrigation" and crop.growth_stage=="Vegetative")))
    return forward_chain(RULES,facts)

# ---------------------------- NEW MODULES ----------------------------
DISTRICT_COORDS={
    "Dhaka":(23.8103,90.4125),"Gazipur":(24.0023,90.4264),"Narayanganj":(23.6238,90.5000),
    "Savar":(23.8583,90.2667),"Bogura":(24.8465,89.3770),"Rajshahi":(24.3745,88.6042),
    "Rangpur":(25.7439,89.2752),"Dinajpur":(25.6279,88.6332),"Khulna":(22.8456,89.5403),
    "Jessore":(23.1667,89.2167),"Barishal":(22.7010,90.3535),"Patuakhali":(22.3596,90.3299),
    "Chattogram":(22.3569,91.7832),"Cox's Bazar":(21.4272,92.0058),"Cumilla":(23.4607,91.1809),
    "Noakhali":(22.8696,91.0995),"Sylhet":(24.8949,91.8687),"Moulvibazar":(24.4829,91.7774),
    "Sunamganj":(25.0658,91.3950),"Mymensingh":(24.7471,90.4203),"Jamalpur":(24.9375,89.9378),
    "Faridpur":(23.6071,89.8429),"Kushtia":(23.9013,89.1205),"Pabna":(24.0064,89.2372),
    "Natore":(24.4206,89.0000),"Naogaon":(24.7936,88.9318),"Chapainawabganj":(24.5965,88.2775),
    "Feni":(23.0159,91.3976),"Lakshmipur":(22.9447,90.8282),"Chandpur":(23.2333,90.6667),
    "Bhola":(22.6859,90.6482),"Jhalokati":(22.6406,90.1987),"Pirojpur":(22.5841,89.9720),
    "Barguna":(22.1592,90.1266),"Satkhira":(22.7185,89.0705),"Bagerhat":(22.6516,89.7859),
    "Jhenaidah":(23.5448,89.1539),"Magura":(23.4873,89.4190),"Narail":(23.1725,89.5127),
    "Meherpur":(23.7622,88.6318),"Chuadanga":(23.6402,88.8418),"Sirajganj":(24.4534,89.7007),
    "Joypurhat":(25.0968,89.0227),"Gaibandha":(25.3288,89.5281),"Kurigram":(25.8054,89.6362),
    "Lalmonirhat":(25.9167,89.4500),"Thakurgaon":(26.0337,88.4617),"Panchagarh":(26.3411,88.5542),
    "Netrokona":(24.8700,90.7278),"Kishoreganj":(24.4260,90.9821),"Tangail":(24.2513,89.9167),
    "Manikganj":(23.8617,90.0003),"Munshiganj":(23.5422,90.5305),"Madaripur":(23.1641,90.1897),
    "Shariatpur":(23.2423,90.4348),"Gopalganj":(23.0051,89.8266),"Rangamati":(22.7324,92.2985),
    "Khagrachhari":(23.1193,91.9847),"Bandarban":(22.1953,92.2184)
}
def soil_health(ph,n,p,k,moisture):
    score=100
    score-=min(30,abs(ph-6.5)*12)
    score-=min(25,abs(n-100)*.18)
    score-=min(20,abs(p-25)*.35)
    score-=min(20,abs(k-100)*.18)
    score-=min(15,abs(moisture-50)*.25)
    score=max(0,min(100,score))
    status="Good" if score>=75 else "Moderate" if score>=50 else "Needs attention"
    return round(score),status

def crop_scores(soil,ph,water,season,moisture):
    results=[]
    for name,klass in CROPS.items():
        score=40
        if SOILS[soil] in klass.grows_in: score+=25
        else: score-=15
        if season in klass.season: score+=20
        else: score-=12
        if water=="High" and name in ("Boro Rice","Aman Rice"): score+=12
        elif water=="Low" and name in ("Wheat","Brinjal"): score+=10
        elif water=="Medium" and name in ("Potato","Tomato","Brinjal","Wheat"): score+=8
        if 5.5<=ph<=7.5: score+=8
        elif ph<5.5 and name in ("Potato","Brinjal"): score+=2
        if moisture<30 and name in ("Wheat","Brinjal"): score+=5
        if moisture>70 and name in ("Aman Rice","Boro Rice"): score+=5
        results.append({"Crop":name,"Suitability (%)":max(0,min(100,score)),"Season":klass.season})
    return pd.DataFrame(results).sort_values("Suitability (%)",ascending=False)

def get_weather(district):
    lat,lon=DISTRICT_COORDS.get(district,DISTRICT_COORDS["Dhaka"])
    url="https://api.open-meteo.com/v1/forecast"
    params={"latitude":lat,"longitude":lon,"current":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "daily":"precipitation_probability_max,precipitation_sum,temperature_2m_max,temperature_2m_min",
            "forecast_days":5,"timezone":"Asia/Dhaka"}
    response=requests.get(url,params=params,timeout=15)
    response.raise_for_status()
    return response.json()

# ---------------------------- MULTILINGUAL ASSISTANT ----------------------------
def detect_language(text: str) -> str:
    """Detect whether the input is Bangla script, Romanized Bangla, or English."""
    if any('\u0980' <= ch <= '\u09FF' for ch in text):
        return "bn"
    romanized_markers = [
        "koto", "kivabe", "kokhon", "ki", "keno", "dhan", "dhane", "sar", "shor",
        "urea", "pani", "sech", "mati", "rog", "pata", "poka", "brishti", "abohawa",
        "fosol", "alo", "begun", "gom", "boror", "amon", "khabar", "korbo", "dibo",
        "debo", "ache", "hobe", "lagbe"
    ]
    words = text.lower().split()
    if any(w in romanized_markers for w in words):
        return "bn_roman"
    return "en"

def bangla_answer(question: str) -> str:
    q = question.strip().lower()
    if not q:
        return "দয়া করে একটি প্রশ্ন লিখুন। / Please enter a question. / Doya kore ekti proshno likhun."

    lang = detect_language(q)

    # (keywords_list, bn_answer, en_answer, roman_answer)
    knowledge = [
        (
            ["ধান", "আমন", "বোরো", "rice", "paddy", "dhan", "dhane", "amon", "boro"],
            "ধানের জাত ও পরিচর্যা মৌসুম, জমির পানি এবং মাটির ধরনের ওপর নির্ভর করে। জমিতে অতিরিক্ত ইউরিয়া প্রয়োগ করবেন না; মাটি পরীক্ষা অনুযায়ী সার দিন।",
            "Rice variety and care depend on the season, water availability, and soil type. Avoid applying excess Urea; follow soil-test recommendations.",
            "Dhaner jat o porichorja moushum, jomir pani ebong matir dhoroner opor nirbhor kore. Otirikto Urea proyog korben na; mati porikkha onujayi sar din."
        ),
        (
            ["সার", "ইউরিয়া", "টিএসপি", "এমওপি", "fertilizer", "urea", "tsp", "mop", "gypsum", "sar", "shor"],
            "সারের সঠিক মাত্রা মাটির পরীক্ষার ফল, ফসল ও বৃদ্ধির পর্যায়ের ওপর নির্ভর করে। ইউরিয়া ভাগ করে প্রয়োগ করুন এবং ভারী বৃষ্টির আগে সার দেওয়া এড়িয়ে চলুন।",
            "Correct fertilizer doses depend on soil-test results, crop type, and growth stage. Split Urea applications and avoid applying fertilizer right before heavy rain.",
            "Sarer shothik matra matir porikkhar fol, fosol o briddhir porjayer opor nirbhor kore. Urea bhag kore din ebong bhari brishtir age sar deben na."
        ),
        (
            ["পানি", "সেচ", "নিষ্কাশন", "irrigation", "water", "drainage", "pani", "sech", "niskashon"],
            "সেচ দেওয়ার আগে জমির আর্দ্রতা ও আবহাওয়ার পূর্বাভাস দেখুন। ভারী বৃষ্টির সম্ভাবনা থাকলে অপ্রয়োজনীয় সেচ দেবেন না এবং পানি নিষ্কাশনের ব্যবস্থা রাখুন।",
            "Check soil moisture and the weather forecast before irrigating. Avoid unnecessary irrigation if heavy rain is expected, and keep drainage channels clear.",
            "Sech dewar age jomir ardrota o abohawar purbabhas dekhun. Bhari brishtir sombhobona thakle oprojonio sech deben na ebong pani niskashoner byabostha rakhun."
        ),
        (
            ["মাটি", "ph", "অম্ল", "ক্ষার", "soil", "acidic", "alkaline", "mati", "omlo", "khar"],
            "মাটির pH, জৈব পদার্থ এবং N-P-K পরীক্ষার মাধ্যমে মাটির স্বাস্থ্য বোঝা যায়। pH ৫.৫-এর নিচে হলে অম্লীয় এবং ৭.৫-এর ওপরে হলে ক্ষারীয় হিসেবে ধরা হয়।",
            "Soil health is assessed using pH, organic matter, and N-P-K testing. In this app, pH below 5.5 is acidic and above 7.5 is alkaline.",
            "Matir pH, joibo podartho ebong N-P-K porikkhar madhyome matir shasthyo bojha jay. pH 5.5-er niche hole omliyo ebong 7.5-er opore hole khariyo dhora hoy."
        ),
        (
            ["রোগ", "পাতা", "দাগ", "পোকা", "ব্লাইট", "disease", "leaf", "spot", "pest", "blight", "blast", "rog", "pata", "dag", "poka"],
            "পাতার দাগ বা পোকা দেখে একা নিশ্চিত রোগ নির্ণয় করা যায় না। আক্রান্ত গাছের ছবি রাখুন এবং উপজেলা কৃষি অফিস/কৃষি সম্প্রসারণ কর্মকর্তার পরামর্শ নিন।",
            "Leaf spots or pests alone cannot confirm a diagnosis. Save clear photos of affected plants and consult your local Upazila Agriculture Office or extension officer.",
            "Patar dag ba poka dekhe nishchit rog nirnoy kora jay na. Akranto gacher chobi rakhun ebong upojela krishi office/krishi kormokortar poramorsho nin."
        ),
        (
            ["আবহাওয়া", "বৃষ্টি", "তাপমাত্রা", "weather", "rain", "forecast", "temperature", "abohawa", "brishti", "tapmatra"],
            "Weather পেজে আপনার জেলা নির্বাচন করে বর্তমান আবহাওয়া ও পাঁচ দিনের বৃষ্টির পূর্বাভাস দেখুন। বৃষ্টির আগে সার বা সেচের সিদ্ধান্ত সতর্কভাবে নিন।",
            "Select your district on the Weather page to view current conditions and the 5-day rain forecast. Plan irrigation and fertilizer carefully before rain.",
            "Weather page-e apnar jela nirbachon kore bortoman abohawa o 5 diner brishtir purbabhas dekhun. Brishtir age sar ba secher siddhanto sothikbhabe nin."
        ),
        (
            ["আলু", "টমেটো", "বেগুন", "গম", "potato", "tomato", "brinjal", "wheat", "alu", "begun", "gom"],
            "ফসল অনুযায়ী সঠিক মাটি, মৌসুম ও পানির চাহিদা জানতে Crop Recommendation এবং Expert Consultation পেজ ব্যবহার করুন।",
            "Use the Crop Recommendation and Expert Consultation pages to check suitable soil, season, water needs, and fertilizer guidelines for Potato, Tomato, Brinjal, or Wheat.",
            "Fosol onujayi shothik mati, moushum o panir chahida jante Crop Recommendation ebong Expert Consultation page byabohar korun."
        ),
    ]

    for keys, ans_bn, ans_en, ans_roman in knowledge:
        if any(k in q for k in keys):
            if lang == "bn":
                return ans_bn
            elif lang == "bn_roman":
                return ans_roman
            else:
                return ans_en

    if lang == "bn":
        return "দুঃখিত, আমি আপনার প্রশ্নটি পুরোপুরি বুঝতে পারিনি। অনুগ্রহ করে মাটির pH, ধান, সার, সেচ, রোগ বা আবহাওয়া সম্পর্কে আরও নির্দিষ্ট করে লিখুন।"
    elif lang == "bn_roman":
        return "Dukkhito, ami apnar proshno-ti bujhte parini. Onugroho kore matir pH, dhan, sar, sech, rog ba abohawa somporke aro nirdishto kore likhun."
    else:
        return "Sorry, I couldn't quite understand your question. Please ask specifically about rice, fertilizer, irrigation, soil pH, crop diseases, or weather."

def disease_model_predict(uploaded):
    model_path="models/disease_model/model.keras"
    labels_path="models/disease_model/labels.txt"
    if not os.path.exists(model_path) or not os.path.exists(labels_path):
        return None,"Trained model not configured. Add model.keras and labels.txt to models/disease_model/."
    try:
        import tensorflow as tf
        model=tf.keras.models.load_model(model_path)
        image=Image.open(uploaded).convert("RGB").resize((224,224))
        arr=np.asarray(image,dtype="float32")/255.0
        pred=model.predict(arr[None,...],verbose=0)[0]
        labels=[x.strip() for x in open(labels_path,encoding="utf-8") if x.strip()]
        if len(labels)!=len(pred): return None,"Label count does not match model output."
        idx=int(pred.argmax())
        return {"label":labels[idx],"confidence":float(pred[idx])},None
    except Exception as exc:
        return None,f"Model inference failed: {exc}"

# ---------------------------- PDF REPORT ----------------------------
def generate_pdf(farmer,land,crop,season,event,trace,amounts,soil_score):
    buff=BytesIO()
    doc=SimpleDocTemplate(buff,pagesize=A4,rightMargin=38,leftMargin=38,topMargin=35,bottomMargin=35)
    styles=getSampleStyleSheet()
    title=ParagraphStyle("T",parent=styles["Title"],fontSize=18,textColor=colors.HexColor("#14532d"),alignment=TA_CENTER)
    h=ParagraphStyle("H",parent=styles["Heading2"],textColor=colors.HexColor("#15803d"),spaceBefore=12)
    body=styles["BodyText"]; story=[Paragraph("SMART AGRICULTURE EXPERT SYSTEM",title),
                                    Paragraph("Agricultural Consultation Report - Bangladesh",ParagraphStyle("S",parent=body,alignment=TA_CENTER)),
                                    Spacer(1,14),HRFlowable(width="100%",color=colors.green)]
    def p(x): return Paragraph(escape(str(x)),body)
    rows=[["Parameter","Information"],["Farmer",farmer.name],["District",farmer.district],["Land",f"{farmer.land_size_decimal} decimal"],
          ["Crop",crop.name],["Stage",crop.growth_stage],["Season",season],["Event",event],
          ["Soil",land.soil_type],["pH",f"{land.ph_level} ({ph_class(land.ph_level)})"],
          ["Moisture",f"{land.moisture}%"],["Soil health score",f"{soil_score}/100"]]
    story += [Paragraph("Farmer and Field Information",h)]
    t=Table([[p(a),p(b)] for a,b in rows],colWidths=[160,300])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#14532d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),6)])); story.append(t)
    story.append(Paragraph("Expert Recommendations",h))
    for r,_ in trace: story.append(p(f"{r.id} [{r.kind}] {r.then_text}"))
    story.append(Paragraph("Fertilizer Estimate",h))
    if amounts:
        data=[["Fertilizer","kg/decimal","Total kg"]]+[[f.name,f"{q:.2f}",f"{q*farmer.land_size_decimal:.2f}"] for f,q in amounts.items()]
        t=Table(data,colWidths=[180,120,160]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#14532d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),6)])); story.append(t)
    else: story.append(p("No fertilizer quantity calculated for this consultation."))
    story += [Spacer(1,12),p("Disclaimer: Educational rule-based guidance only. Verify fertilizer rates and disease management with current BARC/DAE guidance, soil-test results and a qualified local agricultural officer.")]
    doc.build(story); buff.seek(0); return buff.getvalue()

# ---------------------------- THEME SELECTOR ----------------------------
with st.sidebar:
    theme_choice = st.radio("🎨 Theme", ["Dark", "Light"], horizontal=True)

is_dark = (theme_choice == "Dark")
plotly_template = "plotly_dark" if is_dark else "plotly_white"
px.defaults.template = plotly_template

if is_dark:
    T = {
        "bg": "#061610",          # Deep emerald dark background
        "panel": "#0b2218",       # Dark green sidebar
        "card": "#102d20",        # Emerald card surface
        "border": "#24523b",      # Rich green border
        "text": "#eaf7ef",        # Crisp mint-white text
        "muted": "#9ec2ac",       # Soft sage muted text
        "green": "#22c55e",       # Bright emerald accent
        "btn_bg": "#153b29",      # Dark green button
        "btn_hover": "#1c4f36",   # Hover emerald
        "input_bg": "#0e291d",    # Dark green input
        "link": "#6ee7a0",
        "hero_bg": "linear-gradient(115deg,#092b1b,#0f5c39 55%,#168a50)",
        "hero_border": "#2a704c",
        "hero_text": "#ffffff",
        "hero_sub": "#d7f5e5",
        "header_bg": "rgba(6,22,16,.92)",
    }
else:
    T = {
        "bg": "#e6f4ea",          # Soft mint/sage green background
        "panel": "#d7eee0",       # Slightly deeper sage green sidebar
        "card": "#f0f9f3",        # Fresh light-green card surface
        "border": "#9fc9ae",      # Clear botanical green border
        "text": "#0e2a1d",        # Deep forest-green text
        "muted": "#3a634b",       # Muted moss-green text
        "green": "#15803d",       # Forest emerald accent
        "btn_bg": "#c9e8d3",      # Soft green button
        "btn_hover": "#b0dcbe",   # Deeper green hover
        "input_bg": "#e2f3e8",    # Light greenish input box
        "link": "#14532d",
        "hero_bg": "linear-gradient(115deg,#14532d,#16a34a)",
        "hero_border": "#15803d",
        "hero_text": "#ffffff",
        "hero_sub": "#dcfce7",
        "header_bg": "rgba(230,244,234,.92)",
    }

# ---------------------------- PREMIUM UI ----------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {{
  --agri-bg: {T["bg"]};
  --agri-panel: {T["panel"]};
  --agri-card: {T["card"]};
  --agri-border: {T["border"]};
  --agri-text: {T["text"]};
  --agri-muted: {T["muted"]};
  --agri-green: {T["green"]};
}}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
  font-family: 'Manrope','Hind Siliguri',sans-serif;
}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] {{
  background: var(--agri-bg) !important;
  color: var(--agri-text) !important;
}}
.block-container {{padding-top:1.35rem; padding-bottom:2.5rem; max-width:1500px;}}
[data-testid="stHeader"] {{background:{T["header_bg"]} !important;}}
[data-testid="stSidebar"] {{
  background:var(--agri-panel) !important;
  border-right:1px solid var(--agri-border) !important;
}}
[data-testid="stSidebar"] * {{color:var(--agri-text);}}
[data-testid="stMetric"] {{
  background:var(--agri-card) !important;
  border:1px solid var(--agri-border) !important;
  padding:16px 18px; border-radius:16px;
  box-shadow:0 4px 16px rgba(0,0,0,{"0.16" if is_dark else "0.06"});
}}
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {{color:var(--agri-muted) !important;}}
[data-testid="stMetricValue"] {{color:var(--agri-text) !important;}}
[data-testid="stVerticalBlockBorderWrapper"] {{
  background:var(--agri-card) !important;
  border:1px solid var(--agri-border) !important;
  border-radius:16px;
}}
.stTextInput input, .stNumberInput input, .stTextArea textarea,
.stSelectbox [data-baseweb="select"], .stMultiSelect [data-baseweb="select"] {{
  background:{T["input_bg"]} !important; color:var(--agri-text) !important;
  border-color:var(--agri-border) !important; border-radius:10px !important;
}}
[data-baseweb="popover"], [data-baseweb="menu"] {{background:{T["input_bg"]} !important;}}
[data-baseweb="menu"] * {{color:var(--agri-text) !important;}}
.stSlider [data-baseweb="slider"] {{color:var(--agri-green);}}
.stRadio label, .stCheckbox label, .stToggle label {{color:var(--agri-text) !important;}}
.stTabs [data-baseweb="tab-list"] {{gap:8px;}}
.stTabs [data-baseweb="tab"] {{background:var(--agri-card); border-radius:9px 9px 0 0; color:var(--agri-text);}}
.stDataFrame, [data-testid="stTable"] {{background:var(--agri-card); color:var(--agri-text);}}
[data-testid="stAlert"] {{border-radius:12px;}}
.stCaption, [data-testid="stCaptionContainer"] {{color:var(--agri-muted) !important;}}
h1,h2,h3,h4 {{color:var(--agri-text) !important;}}
p,li,label {{color:var(--agri-text);}}
a {{color:{T["link"]} !important;}}
div.stButton>button {{
  border-radius:11px; border:1px solid var(--agri-border);
  background:{T["btn_bg"]}; color:var(--agri-text); font-weight:650;
  transition:all .18s ease;
}}
div.stButton>button:hover {{border-color:var(--agri-green); background:{T["btn_hover"]};}}
div.stButton>button[kind="primary"] {{
  background:linear-gradient(90deg,#15803d,#22c55e) !important;
  border:0 !important; color:#ffffff !important; font-weight:800;
}}
.hero {{
  background:{T["hero_bg"]};
  padding:30px 34px; border:1px solid {T["hero_border"]}; border-radius:22px;
  color:{T["hero_text"]}; box-shadow:0 10px 28px rgba(0,0,0,{"0.25" if is_dark else "0.10"}); margin-bottom:24px;
}}
.hero h1 {{color:{T["hero_text"]} !important; font-size:2.05rem; font-weight:800; margin:0;}}
.hero p {{color:{T["hero_sub"]}; margin:8px 0 0;}}
.eyebrow {{color:#dcfce7; font-size:.75rem; letter-spacing:2px; font-weight:700;}}
hr {{border-color:var(--agri-border) !important;}}
</style>
<div class="hero">
 <div class="eyebrow">BANGLADESH • DATA-DRIVEN FARMING</div>
 <h1>🌿 Ai Agricalture Assistant — Smart Agriculture</h1>
 <p>Rule-based expert advice, soil intelligence and weather-aware farming support.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 👨‍🌾 Farmer Profile")
    farmer=Farmer(st.text_input("Farmer name","Rahim Uddin"),st.selectbox("District",sorted(DISTRICT_COORDS),index=sorted(DISTRICT_COORDS).index("Bogura")),
                  st.number_input("Land size (decimal)",1.0,10000.0,33.0,1.0))
    st.markdown("## 🌱 Field Conditions")
    soil_type=st.selectbox("Soil type",list(SOILS))
    moisture=st.slider("Soil moisture (%)",0,100,50)
    ph=st.slider("Soil pH",3.5,9.0,6.5,.1)
    nitrogen=st.selectbox("Nitrogen status",["Low","Medium","High"],1)
    water=st.selectbox("Water availability",["Low","Medium","High"],1)
    rain=st.toggle("Heavy rain forecasted")
    season=st.radio("Season",["Kharif","Rabi"],horizontal=True)
    event=st.selectbox("Farming event",["Planting","Irrigation","Harvesting"])
    st.markdown("---")
    st.caption("N-P-K values are optional soil-test inputs (mg/kg); enter lab values when available.")
    n_value=st.number_input("Nitrogen (mg/kg)",0.0,1000.0,80.0)
    p_value=st.number_input("Phosphorus (mg/kg)",0.0,1000.0,20.0)
    k_value=st.number_input("Potassium (mg/kg)",0.0,1000.0,90.0)
    st.markdown("### Fertilizer prices (Tk/kg)")
    prices={f:st.number_input(f.name,0.0,1000.0,0.0) for f in (Urea,TSP,MoP,Gypsum)}

land=Land(soil_type,moisture,ph,rain,nitrogen,water,n_value,p_value,k_value)
soil_score,soil_status=soil_health(ph,n_value,p_value,k_value,moisture)

pages=["Overview","Expert Consultation","Soil Health","Crop Recommendation","Weather","Disease Detection","Analytics","Rule Explorer","Bangla Assistant","Bangladesh Map","Knowledge Base"]
page=st.sidebar.radio("NAVIGATION",pages,label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Ai Agriculture Assistant • Academic prototype • Verify advice locally")

# ---------------------------- OVERVIEW ----------------------------
if page=="Overview":
    st.subheader("Farm intelligence overview")
    a,b,c,d=st.columns(4)
    a.metric("Soil health",f"{soil_score}/100",soil_status)
    b.metric("Soil pH",f"{ph:.1f}",ph_class(ph))
    c.metric("Moisture",f"{moisture}%",moisture_class(moisture))
    d.metric("Rule base",f"{len(RULES)} rules","Forward chaining")
    left,right=st.columns([1.3,1])
    with left:
        st.markdown("### Your current field profile")
        st.write(f"**{farmer.district}** · {farmer.land_size_decimal:g} decimal · {soil_type} soil · {season} season")
        chart=pd.DataFrame({"Indicator":["Soil health","Moisture","pH suitability"],"Score":[soil_score,moisture, max(0,100-abs(ph-6.5)*20)]})
        st.plotly_chart(px.bar(chart,x="Indicator",y="Score",range_y=[0,100],color="Indicator",title="Field condition indicators"),use_container_width=True)
    with right:
        st.markdown("### Quick actions")
        for label,target in [("Run expert consultation","Expert Consultation"),("Analyze soil health","Soil Health"),("View weather forecast","Weather"),("Explore crop suitability","Crop Recommendation")]:
            if st.button(label,use_container_width=True): st.session_state["page_jump"]=target; st.rerun()
        if "page_jump" in st.session_state:
            st.info(f"Choose **{st.session_state['page_jump']}** from the navigation.")
    st.info("This dashboard provides educational decision support. Soil scores and crop suitability are heuristic estimates, not certified laboratory or agronomist assessments.")

# ---------------------------- EXPERT CONSULTATION ----------------------------
elif page=="Expert Consultation":
    st.subheader("🩺 Forward-chaining expert consultation")
    x,y,z=st.columns(3)
    category=x.selectbox("Crop category",["Rice","Wheat","Vegetables"])
    crop_name=y.selectbox("Crop",[n for n,k in CROPS.items() if k.category==category])
    stage=z.selectbox("Growth stage",["Seedling","Vegetative","Flowering","Maturity"])
    symptoms_options=sorted({s for d in DISEASES if crop_name in d[1] for s in d[3]})
    symptoms=st.multiselect("Visible symptoms (optional)",symptoms_options)
    if st.button("Generate expert advice",type="primary",use_container_width=True):
        crop=Crop(crop_name,category,stage,symptoms)
        facts,trace,blocked=consult(farmer,land,crop,season,event)
        amounts={}
        klass=CROPS[crop_name]
        if "urea_factor" in facts: amounts[Urea]=klass.requires[Urea]/3*facts["urea_factor"]
        if facts.get("basal"):
            amounts.update({f:klass.requires[f] for f in (TSP,MoP,Gypsum)})
            amounts[MoP]*=facts.get("mop_factor",1)
        st.session_state["consultation"]={"farmer":farmer,"land":land,"crop":crop,"season":season,"event":event,
                                          "facts":facts,"trace":trace,"blocked":blocked,"amounts":amounts,"score":soil_score}
    result=st.session_state.get("consultation")
    if result:
        trace=result["trace"]; amounts=result["amounts"]
        k1,k2,k3=st.columns(3)
        k1.metric("Rules fired",len(trace)); k2.metric("Exceptions",sum(r.kind=="Exception" for r,_ in trace))
        k3.metric("Disease rule matches",sum(r.card=="Disease" for r,_ in trace))
        for rule,_ in trace:
            if rule.kind=="Exception": st.warning(f"{rule.id}: {rule.then_text}")
        cards=st.columns(2)
        for idx,card in enumerate(["Crop","Fertilizer","Irrigation","Disease"]):
            with cards[idx%2]:
                with st.container(border=True):
                    st.markdown(f"### { {'Crop':'🌾','Fertilizer':'🧪','Irrigation':'💧','Disease':'🔬'}[card]} {card}")
                    matches=[r for r,_ in trace if r.card==card]
                    if matches:
                        for r in matches: st.write(f"**{r.id}** · {r.then_text}")
                    else: st.caption("No matching rule for the selected conditions.")
                    if card=="Fertilizer" and amounts:
                        st.dataframe(pd.DataFrame([{"Fertilizer":f.name,"kg/decimal":q,"Total kg":q*farmer.land_size_decimal} for f,q in amounts.items()]),hide_index=True,use_container_width=True)
                    if card=="Disease" and not matches:
                        st.caption("No matching symptom rule. This does not rule out disease.")
        total_cost = sum(
            q * farmer.land_size_decimal * prices.get(f, 0.0)
            for f, q in amounts.items()
        )
        if total_cost: st.metric("Estimated listed fertilizer cost (Tk)",f"{total_cost:,.0f}")
        st.markdown("### 📄 Consultation report")
        pdf=generate_pdf(result["farmer"],result["land"],result["crop"],result["season"],result["event"],trace,amounts,result["score"])
        st.download_button("Download PDF advice report",pdf,file_name=f"{result['crop'].name.replace(' ','_')}_Advice_Report.pdf",mime="application/pdf",type="primary")
        with st.expander("Full reasoning trace",expanded=True):
            for i,(r,matched) in enumerate(trace,1):
                st.markdown(f"**{i}. {r.id} — {r.kind}**")
                st.write(f"IF: {r.if_text}")
                st.write(f"THEN: {r.then_text}")
                st.code(f"Matched facts: {matched}\nFacts added: {r.adds}\nOverrides: {r.overrides}")
            for target,by in result["blocked"].items(): st.caption(f"{target} blocked by {by}.")

# ---------------------------- SOIL HEALTH ----------------------------
elif page=="Soil Health":
    st.subheader("🧪 Advanced soil health analysis")
    st.metric("Indicative soil health score",f"{soil_score}/100",soil_status)
    g1,g2=st.columns(2)
    with g1:
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=soil_score,
            title={"text": "Soil health index"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": T["text"]},
                "bar": {"color": T["green"]},
                "bgcolor": T["card"],
                "bordercolor": T["border"],
                "steps": [
                    {"range": [0, 50], "color": "#382323" if is_dark else "#fee2e2"},
                    {"range": [50, 75], "color": "#40351c" if is_dark else "#fef3c7"},
                    {"range": [75, 100], "color": "#17442c" if is_dark else "#dcfce7"},
                ],
            },
        ))
        gauge_fig.update_layout(
            template=plotly_template,
            paper_bgcolor=T["bg"],
            font_color=T["text"],
        )
        st.plotly_chart(gauge_fig, use_container_width=True)
    with g2:
        st.markdown("#### Field interpretation")
        st.write(f"pH: **{ph_class(ph)}** ({ph})")
        st.write(f"Moisture: **{moisture_class(moisture)}** ({moisture}%)")
        st.write(f"Soil type: **{soil_type}** — {SOILS[soil_type].traits}")
        st.write(f"N-P-K lab inputs: **{n_value:g} / {p_value:g} / {k_value:g} mg/kg**")
    st.warning("The score uses illustrative heuristic weights. NPK sufficiency depends on crop, extraction method, units and Bangladesh soil-test interpretation; do not use this score as a fertilizer prescription.")
    st.plotly_chart(px.bar(pd.DataFrame({"Nutrient":["N","P","K"],"Entered lab value":[n_value,p_value,k_value]}),x="Nutrient",y="Entered lab value",title="Entered N-P-K soil test values"),use_container_width=True)
    tips=[]
    if ph<5.5: tips.append("Soil is acidic: request lime requirement from a soil test before applying lime.")
    elif ph>7.5: tips.append("Soil is alkaline: add organic matter where appropriate and test micronutrient availability.")
    else: tips.append("pH falls in this application's broad suitable band.")
    if moisture<30: tips.append("Moisture is low: check root-zone moisture and irrigation need.")
    elif moisture>70: tips.append("Moisture is high: check drainage and waterlogging.")
    if soil_type=="Sandy": tips.append("Sandy soil: split nutrient applications and add suitable organic matter.")
    if soil_type=="Clay": tips.append("Clay soil: maintain drainage and avoid working soil when excessively wet.")
    for tip in tips: st.write("• "+tip)

# ---------------------------- CROP RECOMMENDATION ----------------------------
elif page=="Crop Recommendation":
    st.subheader("🌾 Smart crop recommendation")
    scores=crop_scores(soil_type,ph,water,season,moisture)
    st.caption("Transparent rule-inspired suitability estimate; it is not a yield forecast.")
    st.plotly_chart(px.bar(scores.sort_values("Suitability (%)"),x="Suitability (%)",y="Crop",orientation="h",color="Suitability (%)",range_x=[0,100],title="Crop suitability ranking"),use_container_width=True)
    st.dataframe(scores,hide_index=True,use_container_width=True)
    best=scores.iloc[0]
    st.success(f"Top-ranked candidate: {best['Crop']} — {best['Suitability (%)']}% indicative suitability.")
    st.write("Check local variety availability, planting calendar, salinity/flood risk, market access and DAE advice before choosing.")

# ---------------------------- WEATHER ----------------------------
elif page=="Weather":
    st.subheader("⛅ District weather and farming outlook")
    if st.button("Fetch live weather forecast",type="primary"):
        try: st.session_state["weather_data"]=get_weather(farmer.district); st.session_state["weather_district"]=farmer.district
        except Exception as e: st.error(f"Weather service unavailable: {e}")
    weather=st.session_state.get("weather_data")
    if weather and st.session_state.get("weather_district")==farmer.district:
        current=weather["current"]; daily=weather["daily"]
        w1,w2,w3,w4=st.columns(4)
        w1.metric("Temperature",f"{current['temperature_2m']} °C")
        w2.metric("Humidity",f"{current['relative_humidity_2m']}%")
        w3.metric("Precipitation",f"{current['precipitation']} mm")
        w4.metric("Wind",f"{current['wind_speed_10m']} km/h")
        forecast=pd.DataFrame({"Date":daily["time"],"Rain probability (%)":daily["precipitation_probability_max"],"Rain (mm)":daily["precipitation_sum"],"Max temp (°C)":daily["temperature_2m_max"],"Min temp (°C)":daily["temperature_2m_min"]})
        st.plotly_chart(px.bar(forecast,x="Date",y="Rain probability (%)",title="Five-day precipitation probability"),use_container_width=True)
        st.dataframe(forecast,hide_index=True,use_container_width=True)
        if max(daily["precipitation_probability_max"] or [0])>=60: st.warning("Rain probability is elevated: review drainage and avoid unnecessary irrigation or fertilizer application immediately before heavy rain.")
        else: st.info("No high rain-probability alert in this forecast. Still check field moisture before irrigation.")
    else: st.info("Press the button to load the latest available forecast for the selected district. Internet connection required.")
    st.caption("Weather data: Open-Meteo. Forecasts can change and are not a substitute for official warnings.")

# ---------------------------- DISEASE IMAGE ----------------------------
elif page=="Disease Detection":
    st.subheader("🔬 Plant disease image screening")
    uploaded=st.file_uploader("Upload a clear plant-leaf image",type=["jpg","jpeg","png"])
    if uploaded:
        st.image(uploaded,caption="Uploaded image",use_container_width=True)
        if st.button("Analyze image with configured model",type="primary"):
            uploaded.seek(0)
            prediction,error=disease_model_predict(uploaded)
            if error: st.warning(error)
            else:
                st.metric("Model output",prediction["label"],f"{prediction['confidence']*100:.1f}% confidence")
                if prediction["confidence"]<.70: st.warning("Low confidence: do not rely on this output.")
                st.info("This is an AI model prediction, not a confirmed diagnosis. Seek local agricultural advice.")
    else: st.info("Upload an image to preview it. A trained model is required for image-based prediction.")
    st.markdown("#### Configure your own trained model")
    st.code("models/disease_model/\\n  model.keras\\n  labels.txt",language="text")
    st.caption("Model contract: Keras model input must accept RGB 224×224 images normalized to [0,1]. labels.txt must contain one class name per line in model-output order.")

# ---------------------------- ANALYTICS ----------------------------
elif page=="Analytics":
    st.subheader("📊 Interactive farm analytics")
    crops_df=crop_scores(soil_type,ph,water,season,moisture)
    l,r=st.columns(2)
    with l:
        st.plotly_chart(px.pie(names=["Acidic","Suitable","Alkaline"],values=[int(ph<5.5),int(5.5<=ph<=7.5),int(ph>7.5)],hole=.55,title="Soil pH category"),use_container_width=True)
    with r:
        st.plotly_chart(px.bar(crops_df,x="Crop",y="Suitability (%)",color="Suitability (%)",range_y=[0,100],title="Crop suitability comparison"),use_container_width=True)
    st.plotly_chart(px.line(pd.DataFrame({"Moisture threshold":["Dry","Moist","Wet"],"Boundary (%)":[30,70,100]}),x="Moisture threshold",y="Boundary (%)",markers=True,title="Moisture classification boundaries"),use_container_width=True)
    st.caption("Charts use current sidebar inputs and heuristic scoring, not historical farm measurements.")

# ---------------------------- RULE EXPLORER ----------------------------
elif page=="Rule Explorer":
    st.subheader("🧠 Visual forward-chaining rule explorer")
    st.write("The engine repeatedly selects the highest-priority eligible rule, adds its facts, and blocks overridden rules.")
    crop_for_rules=st.selectbox("Crop for rule simulation",list(CROPS),key="rule_crop")
    stage_for_rules=st.selectbox("Growth stage",["Seedling","Vegetative","Flowering","Maturity"],key="rule_stage")
    if st.button("Run rule simulation",type="primary"):
        simulated_crop=Crop(crop_for_rules,CROPS[crop_for_rules].category,stage_for_rules,[])
        facts,trace,blocked=consult(farmer,land,simulated_crop,season,event)
        st.session_state["rule_sim"]=(facts,trace,blocked)
    if "rule_sim" in st.session_state:
        facts,trace,blocked=st.session_state["rule_sim"]
        nodes=["Input facts"]+[r.id for r,_ in trace]+["Final advice"]
        fig=go.Figure()
        for i,node in enumerate(nodes):
            fig.add_trace(go.Scatter(x=[i],y=[0],mode="markers+text",text=[node],textposition="top center",marker={"size":34},showlegend=False))
            if i<len(nodes)-1: fig.add_annotation(x=i+.5,y=0,ax=i,ay=0,axref="x",ayref="y",text="→",showarrow=False,font={"size":24})
        fig.update_layout(
            template=plotly_template,
            paper_bgcolor=T["bg"],
            plot_bgcolor=T["card"],
            font_color=T["text"],
            title="Rule execution sequence",
            xaxis={"visible": False},
            yaxis={"visible": False},
            height=220,
            margin={"l": 10, "r": 10, "t": 50, "b": 10},
        )
        st.plotly_chart(fig,use_container_width=True)
        for i,(rule,matched) in enumerate(trace,1):
            with st.expander(f"{i}. {rule.id} · {rule.kind} · priority {rule.priority}"):
                st.write("IF",rule.if_text); st.write("THEN",rule.then_text); st.json({"matched":matched,"added":rule.adds,"overrides":rule.overrides})
        st.write("Blocked rules:",blocked or "None")
    st.markdown("#### Rule inventory")
    st.dataframe(pd.DataFrame([{"ID":r.id,"Kind":r.kind,"Card":r.card,"Priority":r.priority,"IF":r.if_text,"THEN":r.then_text,"Overrides":", ".join(r.overrides)} for r in RULES]),hide_index=True,use_container_width=True)

# ---------------------------- BANGLA ASSISTANT ----------------------------
elif page=="Bangla Assistant":
    st.subheader("💬 Multilingual Agriculture Assistant (বাংলা / English / Romanized)")
    st.caption("Ask in Bangla, English, or Romanized Bangla. (Knowledge-base assistant)")
    question = st.text_area(
        "আপনার কৃষি বিষয়ক প্রশ্ন লিখুন / Write your question",
        placeholder="e.g., ধানের জমিতে কখন সেচ দেব? | When should I apply Urea? | Dhaner jomite kokhon sech debo?"
    )
    if st.button("Get Answer / উত্তর দেখুন", type="primary"):
        answer = bangla_answer(question)
        st.markdown(f"**Answer / উত্তর:** {answer}")
    st.info("For final decisions on diseases, pesticides, or fertilizer doses, consult your local Upazila Agriculture Office / DAE officer.")

# ---------------------------- BANGLADESH MAP ----------------------------
elif page == "Bangladesh Map":
    st.subheader("🗺️ Bangladesh agricultural district map")
    map_df = pd.DataFrame([
        {
            "District": d,
            "Latitude": v[0],
            "Longitude": v[1],
            "Selected": d == farmer.district,
        }
        for d, v in DISTRICT_COORDS.items()
    ])
    map_df["Marker size"] = map_df["Selected"].map({True: 18, False: 8})

    fig = px.scatter_map(
        map_df,
        lat="Latitude",
        lon="Longitude",
        hover_name="District",
        color="Selected",
        size="Marker size",
        zoom=5.2,
        center={"lat": 23.7, "lon": 90.35},
        map_style="open-street-map",
        title="District reference points (not administrative boundaries)",
    )

    fig.update_layout(
        template=plotly_template,
        paper_bgcolor=T["bg"],
        plot_bgcolor=T["bg"],
        font_color=T["text"],
        height=650,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Map markers are approximate district reference coordinates, not"
        " district boundary polygons or official crop-statistics data."
    )
    st.write(
        f"Selected district: **{farmer.district}**. Use Weather to retrieve"
        " its forecast."
    )

# ---------------------------- KNOWLEDGE BASE ----------------------------
elif page=="Knowledge Base":
    st.subheader("📚 Knowledge base and ontology")
    def ontology_tree(cls,depth=0):
        label=getattr(cls,"name",cls.__name__)
        return "    "*depth+label+"\n"+"".join(ontology_tree(c,depth+1) for c in cls.__subclasses__())
    st.markdown("#### Ontology hierarchy")
    st.code(ontology_tree(KnowledgeEntity))
    st.markdown("#### Crop and fertilizer relationships")
    st.dataframe(pd.DataFrame([{"Crop":n,"Season":k.season,"Suitable soil":", ".join(s.name for s in k.grows_in),
                                "Fertilizer requirement (kg/decimal)":", ".join(f"{f.name}: {q}" for f,q in k.requires.items())} for n,k in CROPS.items()]),hide_index=True,use_container_width=True)
    st.markdown("#### Disease knowledge base")
    st.dataframe(pd.DataFrame([{"ID":d[0],"Crops":", ".join(d[1]),"Condition":d[2],"Symptoms":"; ".join(d[3]),"Advice":d[4]} for d in DISEASES]),hide_index=True,use_container_width=True)
    st.metric("Total rules",len(RULES))
    st.dataframe(pd.DataFrame([{"ID":r.id,"Type":r.kind,"Priority":r.priority,"IF":r.if_text,"THEN":r.then_text} for r in RULES]),hide_index=True,use_container_width=True)