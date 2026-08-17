import re
import json
import ast
import time
from pathlib import Path
from ollama import Client

# ===== CONFIGURATION =====
ROOT_DIR = Path("Data")  # Traite le répertoire courant
BATCH_SIZE = 5        # Nombre de fichiers par batch
LOG_FILE = Path("traitement_log.txt")  # Fichier de suivi
client = Client()  # mistral:7b

# ===== FONCTIONS =====
def extract_transcripts(file_path):
    """Extrait le texte entre les iframes et ####, en excluant les citations (>)."""
    max_retries = 2
    for attempt in range(max_retries):
        print(f"📄 Extraction des snips de {file_path.name} (tentative {attempt + 1}/{max_retries})...")
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Trouver toutes les iframes et extraire jusqu'à la prochaine section ####
        iframes = list(re.finditer(r'<iframe[^>]*>.*?</iframe>', content))
        snip_sections = []
        for iframe in iframes:
            start_pos = iframe.end()  # <-- Renommé en start_pos
            next_section = re.search(r'\n####', content[start_pos:])
            end_pos = start_pos + next_section.start() if next_section else len(content)  # <-- Renommé en end_pos
            section = content[start_pos:end_pos].strip()
            snip_sections.append(section)

        all_texts = []
        for section in snip_sections:
            # Nettoyer les balises HTML
            text = re.sub(r'<[^>]+>', '', section)
            text = re.sub(r'\s+', ' ', text).strip()

            if not text:
                continue

            # Filtrer les citations (>) et les lignes vides
            lines = [line.strip() for line in text.split('\n')
                     if line.strip() and not line.strip().startswith('>')]
            cleaned_text = '\n'.join(lines)

            if not cleaned_text:
                continue

            # Extraire les bullet points ou utiliser le texte brut
            bullet_points = []
            for line in cleaned_text.split('\n'):
                line = line.strip()
                if line.startswith('- '):
                    bullet_points.append(line[2:].strip())
                elif line.startswith('**') and ': ' in line:
                    line = re.sub(r'^\*\*(.*?)\*\*:\s*', '', line)
                    if line:
                        bullet_points.append(line)

            if bullet_points:
                all_texts.append("\n".join(bullet_points))
            else:
                all_texts.append(cleaned_text)

        combined = "\n\n".join(all_texts)

        # Limite de caractères
        if len(combined) > 180000:
            combined = combined[:180000]
            print(f"  ⚠️ Texte tronqué à 180000 caractères.")

        total_snips = len(re.findall(r'<iframe[^>]*>', content))

        # Relance si 0 extrait mais des snips présents
        if len(all_texts) == 0 and total_snips > 0:
            if attempt < max_retries - 1:
                print(f"  ⚠️ Extraction échouée (0 extrait sur {total_snips} snips), relance...")
                continue
            else:
                print(f"  ❌ Extraction échouée après {max_retries} tentatives. À retraiter.")
                return "RETRY"

        # Détection audio-only
        if not combined.strip() or (total_snips > len(all_texts) and len(all_texts) == 1) or (len(all_texts) == 1 and len(combined) < 100):
            print(f"  ⚠️ Fichier audio-only détecté ({total_snips} snips, {len(all_texts)} extrait).")
            return None
        
        print(f"  ✅ {len(all_texts)} snips extraits ({len(combined)} caractères)")
        return combined


def process_batch(file_list):
    """Traite un batch de fichiers avec gestion des erreurs."""
    for file_path in file_list:
        try:
            print(f"\n  📝 Traitement de {file_path.name}...")
            update_markdown_file(file_path)
            # Marquer comme traité dans le log
            with open(LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(f"{file_path.resolve().as_posix().lower()}\n")  # ✅ Minuscules + slashes
        except Exception as e:
            print(f"    ❌ Erreur sur {file_path.name}: {e}")


def get_untreated_files():
    """Récupère la liste des fichiers non encore traités."""
    all_files = list(ROOT_DIR.glob("**/*.md"))  # ✅ Garde les objets Path (pas de .as_posix())
    treated_files = set()
    if LOG_FILE.exists():
        with open(LOG_FILE, 'r', encoding='utf-8') as f:
            treated_files = {
                Path(line.strip().replace('\\', '/')).resolve().as_posix().lower() 
                for line in f 
                if line.strip()
                }
    return [
        f for f in all_files
        if f.resolve().as_posix().lower() not in treated_files
    ]


def detect_language(text):
    """Détecte si le texte est plutôt en français ou en anglais."""
    fr_keywords = ['le ', 'la ', 'les ', 'de ', 'des ', 'un ', 'une ', 'et ', 'est ', 'en ', 'à ']
    en_keywords = ['the ', 'a ', 'an ', 'and ', 'is ', 'in ', 'of ', 'to ', 'it ', 'for ']

    text_lower = text.lower()
    fr_count = sum(text_lower.count(kw) for kw in fr_keywords)
    en_count = sum(text_lower.count(kw) for kw in en_keywords)

    return 'fr' if fr_count > en_count else 'en'


def clean_apostrophes(text):
    """Remplace TOUTES les doubles apostrophes/guillemets par des simples apostrophes."""
    if not isinstance(text, str):
        return text
    # Remplacer les doubles apostrophes
    text = text.replace("''", "'")
    # Remplacer les guillemets autour des mots avec élisions
    text = re.sub(r'"(\w+[\'’]\w+|\w+)"', r"'\1'", text)
    # Remplacer les guillemets simples autour des mots
    text = re.sub(r'"(\w+)"', r"'\1'", text)
    return text


def extract_json_block(text):
    """Extrait et normalise le premier bloc JSON trouvé dans text.

    Tentatives:
    - Supprime les fences de code Markdown
    - Extrait du premier '{' au dernier '}'
    - Essaye json.loads
    - Essaye ast.literal_eval (tolérant aux quotes simples)
    - Supprime virgules finales et retente json.loads
    """
    if not text or not text.strip():
        raise ValueError("Réponse vide du modèle.")

    # Supprimer fences ```json``` et ```
    cleaned = re.sub(r'```(?:json)?', '', text, flags=re.IGNORECASE).strip()
    cleaned = cleaned.replace('```', '')

    # Retirer les préfaces comme "Voici le JSON :" ou "Output:"
    cleaned = re.sub(r"^[^\{\n]*\{" , '{', cleaned, count=1)

    # Trouver premier { et dernier }
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start == -1 or end == -1 or end < start:
        raise ValueError("Aucun bloc JSON détecté dans la réponse.")

    candidate = cleaned[start:end+1].strip()

    # Première tentative: json.loads strict
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Deuxième tentative: ast.literal_eval (tolère quotes simples)
    try:
        return ast.literal_eval(candidate)
    except Exception:
        pass

    # Troisième tentative: corriger virgules finales comme '..., }' -> '... }'
    candidate_fixed = re.sub(r',\s*([}\]])', r'\1', candidate)
    try:
        return json.loads(candidate_fixed)
    except Exception:
        pass

    # Si tout échoue, lever une erreur pour logging
    raise ValueError(f"Impossible de parser le JSON. Extrait tenté: {candidate[:1000]}...")


def generate_content(transcripts, episode_title):
    """Génère résumés FR/EN + mots-clés avec ModèleIA."""
    if not transcripts or not transcripts.strip():
        return {
            "resume_fr": "Fichier audio-only - à traiter manuellement.",
            "resume_en": "Audio-only file - manual processing required.",
            "mots_cles_fr": ["audio", "àClasser"],
            "mots_cles_en": ["audio", "toClassify"]
        }

    language = detect_language(transcripts)
    print(f"🤖 Appel à ModèleIA pour : '{episode_title[:50]}...'")
    print(f"  Taille du texte : {len(transcripts)} caractères")

    # Calculer la longueur MINIMUM (pas une plage)
    text_length = len(transcripts)
    if text_length < 2000:
        min_length = 400
    else:
        min_length = int(text_length * 0.25)  # 25% (ajustable)

    if language == 'fr':
        # Français natif → FR d'abord, puis traduction EN
        prompt = f"""
Tu es un expert en analyse de podcasts. Je veux que tu résumes les extraits importés. Lorsque c'est pertinent, je souhaite que tu me synthétises les conseils actionnables ou bien les faits présent[...]
        {{
          "resume_fr": "Résumé en français (max 300 mots)",
          "resume_en": "Résumé en anglais (max 300 mots)",
          "mots_cles_fr": "5 mots-clés en français (séparés par des virgules)",
          "mots_cles_en": "5 mots-clés en anglais (séparés par des virgules)"
        }}

        Texte à analyser :
        {transcripts}

        **IMPORTANT** :
        - Ne réponds **JAMAIS** avec du texte en dehors du JSON.
        - Le JSON doit être **valide** (pas de virgules manquantes, accolades fermées, etc.).Voici les extraits d'un épisode intitulé :
"{episode_title}"

Instructions :
1. Génère un résumé en français **d'au moins {min_length} caractères**.
  🚨 RÈGLE TYPOGRAPHIQUE CRITIQUE (À RESPECTER ABSOLUMENT) :
Interdiction formelle : Aucun texte ne doit contenir '' (deux apostrophes).
Corrections obligatoires :
❌ l''école → ✅ l'école
❌ d''un → ✅ d'un
❌ don''t → ✅ don't
❌ it''s → ✅ it's
À faire : Remplace TOUTES les occurrences de '' par ' dans le résumé final.
Vérifie : Si ton texte contient '', c'est une erreur grave.


2. Traduis ce résumé en anglais (**au moins {min_length} caractères**).
🚨 CRITICAL TYPOGRAPHIC RULE (TO BE ABSOLUTELY RESPECTED): Formal prohibition: No text must contain '' (two apostrophes). Use ONLY single apostrophes (') for contractions
Mandatory fixes: 
❌ don''t → ✅ don't 
❌ it's → ✅ it's 
Do: Replace ALL occurrences of '' with ' in the final summary. 
Check: If your text contains '', this is a serious error.

3. Propose 8 mots-clés en français (3 thèmes centraux + 5 basés sur les bullet points).
4. Traduis ces 8 mots-clés en anglais.

Retourne UNIQUEMENT au format JSON :
{{
    "resume_fr": "Résumé en français...",
    "resume_en": "Summary in English...",
    "mots_cles_fr": ["mot1", "mot2", "mot3", "mot4", "mot5", "mot6", "mot7", "mot8"],
    "mots_cles_en": ["word1", "word2", "word3", "word4", "word5", "word6", "word7", "word8"]
}}
"""
    else:
        # Anglais natif → EN d'abord, puis traduction FR
        prompt = f"""
You are an expert in podcast analysis. I want you to summarize the imported extracts. When it is relevant, I would like you to summarize for me the actionable advice or the facts presented. **ABSOLUTE[...]
"{episode_title}"

Bullet points:
{transcripts}

Instructions:
1. Generate a summary in English **of at least {min_length} characters**.
   **Strict typography rules**:
   - Use ONLY single apostrophes (') for contractions.
   - Examples: "don't" (not "don''t"), "it's" (not "it''s").

2. Translate this summary into French (**at least {min_length} characters**).
3. Propose 8 keywords in English (3 central themes + 5 based on the bullet points).
4. Translate these 8 keywords into French.

Return ONLY in JSON format:
{{
    "resume_fr": "Résumé en français...",
    "resume_en": "Summary in English...",
    "mots_cles_fr": ["mot1", "mot2", "mot3", "mot4", "mot5", "mot6", "mot7", "mot8"],
    "mots_cles_en": ["word1", "word2", "word3", "word4", "word5", "word6", "word7", "word8"]
}}
"""

    try:
        # Paramètres pour plus de déterminisme
        response = client.generate(
            model="llama3.2:3b",
            prompt=prompt,
            temperature=0,
            max_tokens=2000,
        )
        response_text = response.get("response", "")
        if not response_text.strip():
            return {
                "resume_fr": "Réponse vide du modèle IA.",
                "resume_en": "",
                "mots_cles_fr": "",
                "mots_cles_en": ""
            }

        # Tenter d'extraire un JSON robuste depuis la réponse
        try:
            result = extract_json_block(response_text)
        except ValueError as e:
            print(f"  ⚠️ JSON invalide : {e}. Réponse brute : {response_text[:500]}...")
            # Tentative de relance stricte du modèle en demandant uniquement le JSON
            try:
                followup_prompt = (
                    "Your previous output could not be parsed as JSON.\n"
                    "Return ONLY a single valid JSON object and nothing else. Start with '{' and end with '}'.\n"
                    "Previous response:\n" + response_text
                )
                followup = client.generate(
                    model="llama3.2:3b",
                    prompt=followup_prompt,
                    temperature=0,
                    max_tokens=1500,
        ),
                followup_text = followup.get("response", "")
                try:
                    result = extract_json_block(followup_text)
                except ValueError as e2:
                    print(f"  ⚠️ Relance échouée : {e2}. Réponse brute : {followup_text[:500]}...")
                    return {
                        "resume_fr": f"Réponse du modèle IA invalide (JSON). Texte original: {transcripts[:200] if transcripts else ''}...",
                        "resume_en": "",
                        "mots_cles_fr": "",
                        "mots_cles_en": ""
                    }
            except Exception as e2:
                print(f"  ❌ Erreur lors de la relance du modèle : {e2}")
                return {
                    "resume_fr": f"Réponse du modèle IA invalide (JSON). Texte original: {transcripts[:200] if transcripts else ''}...",
                    "resume_en": "",
                    "mots_cles_fr": "",
                    "mots_cles_en": ""
                }

        # Normaliser les types retournés
        # Assurer que mots_cles_* sont des listes
        mots_fr = result.get("mots_cles_fr", [])
        mots_en = result.get("mots_cles_en", [])
        if isinstance(mots_fr, str):
            mots_fr = [s.strip() for s in mots_fr.split(',') if s.strip()]
        if isinstance(mots_en, str):
            mots_en = [s.strip() for s in mots_en.split(',') if s.strip()]
        if not isinstance(mots_fr, list):
            mots_fr = list(mots_fr) if mots_fr is not None else []
        if not isinstance(mots_en, list):
            mots_en = list(mots_en) if mots_en is not None else []

        # Nettoyage typographique final
        resume_fr = result.get("resume_fr", "")
        resume_en = result.get("resume_en", "")
        if resume_fr:
            resume_fr = clean_apostrophes(resume_fr)
        if resume_en:
            resume_en = clean_apostrophes(resume_en)

        return {
            "resume_fr": resume_fr,
            "resume_en": resume_en,
            "mots_cles_fr": mots_fr,
            "mots_cles_en": mots_en
        }
    except Exception as e:
        print(f"  ❌ Erreur ModèleIA : {e}")
        return {
            "resume_fr": f"Résumé non disponible (erreur). Texte original: {transcripts[:200] if transcripts else ''}...",
            "resume_en": "",
            "mots_cles_fr": "",
            "mots_cles_en": ""
        }


def format_yaml_string(text):
    if text is None:  # ✅ Gère le cas où text = None
        return '""'
    """Formate une chaîne pour le YAML (avec | et indentation)."""
    # Remplacer les guillemets par des simples quotes
    text = text.replace('"', "'")
    # Échapper les simples quotes existantes
    text = text.replace("'", "''")
    # Remplacer les sauts de ligne par \n + indentation
    lines = text.split('\n')
    return f"|\n  " + "\n  ".join(line.strip() for line in lines if line.strip())


def update_markdown_file(file_path):
    """Met à jour le fichier avec résumés et mots-clés (format YAML valide)."""
    print(f"📝 Mise à jour de {file_path.name}...")

    # Lire le fichier ET compter les snips DÈS LE DÉBUT
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    total_snips = len(re.findall(r'<iframe[^>]*>', content))  # <-- NOUVELLE LIGNE (avant tout le reste)

    # Extraire le frontmatter et le corps
    frontmatter_match = re.match(r'---\n(.*?)\n---', content, re.DOTALL)
    if frontmatter_match:
        frontmatter = frontmatter_match.group(1)
        body = content[frontmatter_match.end():]
    else:
        frontmatter = ""
        body = content

    # Extraire le titre de l'épisode
    episode_title_match = re.search(r'episode_title:\s*[\'\"](.*?)[\'\"]', frontmatter)
    episode_title = episode_title_match.group(1) if episode_title_match else "Titre inconnu"

    # Extraire les transcripts
    transcripts = extract_transcripts(file_path)

    # cas des fichiers avec que des snips audio
    if transcripts is None:
        # Compter le nombre total de snips pour les métadonnées
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        total_snips = len(re.findall(r'<iframe[^>]*>', content))

        # Marquer comme audio-only dans le frontmatter
        if frontmatter:
            if 'audio_only:' not in frontmatter:
                frontmatter += '\naudio_only: true'
            if 'total_snips:' not in frontmatter:
                frontmatter += f'\ntotal_snips: {total_snips}'
            if 'audio_only_detected_at:' not in frontmatter:
                import datetime
                frontmatter += f'\naudio_only_detected_at: {datetime.datetime.now().isoformat()}'
        else:
            frontmatter = f"""episode_title: "{episode_title}"
audio_only: true
total_snips: {total_snips}
audio_only_detected_at: {datetime.datetime.now().isoformat()}"""
        print(f"  ℹ️ Fichier marqué comme audio-only ({total_snips} snips) : {file_path.name}")
        # Reconstruire le contenu complet
        new_content = f"---\n{frontmatter}\n---\n\n{body}"
        # Sauvegarder
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"  ✅ Fichier audio-only sauvegardé avec succès !")
        return
    
    elif transcripts == "RETRY":
        # Compter le nombre total de snips pour les métadonnées
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        total_snips = len(re.findall(r'<iframe[^>]*>', content))

        # Marquer comme à retraiter dans le frontmatter
        if frontmatter:
            if 'a_retraiter:' not in frontmatter:
                frontmatter += '\na_retraiter: true'
            if 'total_snips:' not in frontmatter:
                frontmatter += f'\ntotal_snips: {total_snips}'
        else:
            frontmatter = f"""episode_title: "{episode_title}"
a_retraiter: true
total_snips: {total_snips}"""
        print(f"  ℹ️ Fichier marqué comme à retraiter ({total_snips} snips) : {file_path.name}")

        # Sauvegarder
        new_content = f"---\n{frontmatter}\n---\n\n{body}"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"  ✅ Fichier à retraiter sauvegardé avec succès !")
        return

    # Nettoyer les marquages obsolètes si le fichier est traité normalement
    if frontmatter and transcripts is not None and transcripts != "RETRY":
        if 'audio_only:' in frontmatter:
            frontmatter = re.sub(r'audio_only: true\n', '', frontmatter)
            print(f"  ℹ️ Correction : suppression de audio_only (faux positif) pour {file_path.name}")
        if 'a_retraiter:' in frontmatter:
            frontmatter = re.sub(r'a_retraiter: true\n', '', frontmatter)
            print(f"  ℹ️ Correction : suppression de a_retraiter pour {file_path.name}")

    # Générer les contenus avec ModèleIA (relance si erreur OU résumé vide)
    max_retries = 2
    results = None
    for attempt in range(max_retries):
        try:
            results = generate_content(transcripts, episode_title)
            text_length = len(transcripts)
            resume_fr_length = len(results.get("resume_fr", ""))
            resume_en_length = len(results.get("resume_en", ""))

            # Vérifier si les résumés sont valides (non vides ET non par défaut)
            # Messages d'erreur à exclure
            error_keywords = ["Fichier audio-only", "Audio-only file", "Réponse du modèle IA invalide", "Résumé non disponible"]
            if (resume_fr_length > 0 and
                resume_en_length > 0 and
                all(keyword not in results["resume_fr"] for keyword in error_keywords) and
                all(keyword not in results["resume_en"] for keyword in error_keywords)):
                break  # Succès

            if attempt < max_retries - 1:
                print(f"  ⚠️ Résumé vide ou par défaut, relance {attempt + 1}/{max_retries}...")

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  ⚠️ Erreur ModèleIA : {str(e)[:50]}..., relance {attempt + 1}/{max_retries}...")
                continue
            else:
                print(f"  ❌ Échec définitif : {str(e)[:50]}...")
                return

    if results is None:
        return
    ratio_fr = (resume_fr_length / text_length * 100) if text_length > 0 else 0
    ratio_en = (resume_en_length / text_length * 100) if text_length > 0 else 0
    
    # Formater les résumés pour YAML (multiligne avec |)
    resume_fr_yaml = format_yaml_string(results.get("resume_fr", ""))
    resume_en_yaml = format_yaml_string(results.get("resume_en", ""))

    # Mettre à jour le frontmatter (version corrigée)
    if frontmatter:
        # Ajouter un saut de ligne si nécessaire
        if not frontmatter.endswith('\n'):
            frontmatter += '\n'

        # Ajouter/mettre à jour chaque champ
        if 'resume_fr:' not in frontmatter:
            frontmatter += f'resume_fr: {resume_fr_yaml}\n'
        else:
            frontmatter = re.sub(r'resume_fr:.*?(?=\n\w+:|\n---)', f'resume_fr: {resume_fr_yaml}', frontmatter, flags=re.DOTALL)

        if 'resume_en:' not in frontmatter:
            frontmatter += f'resume_en: {resume_en_yaml}\n'
        else:
            frontmatter = re.sub(r'resume_en:.*?(?=\n\w+:|\n---)', f'resume_en: {resume_en_yaml}', frontmatter, flags=re.DOTALL)

        if 'mots_cles_fr:' not in frontmatter:
            frontmatter += f'mots_cles_fr: {results.get("mots_cles_fr", "")}\n'
        else:
            frontmatter = re.sub(r'mots_cles_fr:.*', f'mots_cles_fr: {results.get("mots_cles_fr", "")}', frontmatter)

        if 'mots_cles_en:' not in frontmatter:
            frontmatter += f'mots_cles_en: {results.get("mots_cles_en", "")}\n'
        else:
            frontmatter = re.sub(r'mots_cles_en:.*', f'mots_cles_en: {results.get("mots_cles_en", "")}', frontmatter)

        if 'ratio_fr:' not in frontmatter:
            frontmatter += f'ratio_fr: {ratio_fr:.2f}%\n'
        else:
            frontmatter = re.sub(r'ratio_fr:.*', f'ratio_fr: {ratio_fr:.2f}%', frontmatter)

        if 'ratio_en:' not in frontmatter:
            frontmatter += f'ratio_en: {ratio_en:.2f}%\n'
        else:
            frontmatter = re.sub(r'ratio_en:.*', f'ratio_en: {ratio_en:.2f}%', frontmatter)

        if 'traitement:' not in frontmatter:
            frontmatter += 'traitement: true\n'
    else:
        frontmatter = f"""episode_title: "{episode_title}"
resume_fr: {resume_fr_yaml}
resume_en: {resume_en_yaml}
mots_cles_fr: {results.get("mots_cles_fr", "")}
mots_cles_en: {results.get("mots_cles_en", "")}
ratio_fr: {ratio_fr:.2f}%
ratio_en: {ratio_en:.2f}%
traitement: true
"""

    # Reconstruire le contenu complet
    new_content = f"---\n{frontmatter}\n---\n\n{body}"

    # Sauvegarder
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"  ✅ Fichier sauvegardé avec succès !")

# ===== EXÉCUTION =====
if __name__ == "__main__":
    start_time = time.time()  # Chrono global

    # Lister les dossiers de podcasts (triés par ordre alphabétique)
    podcasts_dir = Path("Data")  # <-- CORRIGÉ : chemin relatif
    if not podcasts_dir.exists():
        print("❌ Dossier 'Data' introuvable.")
        exit(1)

    podcast_dirs = sorted([d for d in podcasts_dir.iterdir() if d.is_dir()])
    if not podcast_dirs:
        print("❌ Aucun dossier de podcast trouvé dans 'Data'.")
        exit(1)

    # Proposer chaque podcast un par un
    for podcast_dir in podcast_dirs:
        md_files = sorted(podcast_dir.glob("**/*.md"))  # <-- Ajoute sorted()
        md_count = len(md_files)

        response = input(f"\n🎙️ Traiter '{podcast_dir.name}' ({md_count} fichiers .md) ? [o/n] : ").strip().lower()
        if response != 'o':
            continue

        # Traiter ce podcast
        ROOT_DIR = podcast_dir  # Cible ce dossier
        files_to_treat = get_untreated_files()
        print(f"🎯 {len(files_to_treat)} fichiers à traiter dans {podcast_dir.name}.")

        if not files_to_treat:
            print(f"✅ Aucun fichier à traiter dans {podcast_dir.name}.")
            continue

        # Traiter par batches
        for i in range(0, len(files_to_treat), BATCH_SIZE):
            batch = files_to_treat[i:i+BATCH_SIZE]
            print(f"\n{'='