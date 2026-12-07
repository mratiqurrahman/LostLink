from pathlib import Path
import hashlib, json, re, sys, zipfile
ROOT=Path(__file__).resolve().parents[1]
errors=[]
def check(condition,message):
    if not condition: errors.append(message)
html=(ROOT/'frontend/index.html').read_text(encoding='utf-8')
js=(ROOT/'frontend/app.js').read_text(encoding='utf-8')
css=(ROOT/'frontend/styles.css').read_text(encoding='utf-8')
controller=(ROOT/'backend/src/main/java/com/lostlink/controller/LostLinkApiController.java').read_text(encoding='utf-8')
schema=(ROOT/'database/schema.sql').read_text(encoding='utf-8')
readme=(ROOT/'README.md').read_text(encoding='utf-8')
ml=(ROOT/'ml-service/app.py').read_text(encoding='utf-8')
# Public/private scope
check('/posts/public' not in controller and '@GetMapping("/posts/public")' not in controller,'A public post-list API still exists.')
check('publicPosts' not in controller,'Public post listing method remains.')
check('public-dashboard' in html and 'No public Lost or Found posts' in html,'Public dashboard privacy statement missing.')
check('Explore found items' not in html and 'Home</span>' not in html,'Old public navigation entries remain.')
claim_migration=(ROOT/'database/migrations/20261205_claim_workflow.sql').read_text(encoding='utf-8')
check('/claims' in js and 'data-claim-rank' in js and 'data-claim' in js,'Claim workflow UI or CTA is missing.')
check(all(x in controller for x in ['@PostMapping("/claims")','@GetMapping("/claims/mine")','@GetMapping("/claims/received")','@PostMapping("/claims/{claimId}/verify")','@PostMapping("/claims/{claimId}/questions")','@PostMapping("/claims/{claimId}/answers")','@PostMapping("/claims/{claimId}/decision")']),'One or more backend claim workflow endpoints are missing.')
check('CREATE TABLE IF NOT EXISTS claims' in claim_migration and 'CREATE TABLE IF NOT EXISTS claim_questions' in claim_migration and 'CREATE TABLE IF NOT EXISTS claim_question_answers' in claim_migration,'Claim workflow migration tables are missing.')
check('20261205_claim_workflow.sql' in (ROOT/'database/setup-xampp.bat').read_text(encoding='utf-8'),'Database setup does not apply the Claim Workflow migration.')
check('Select at least 3 private secret details.' in controller and 'const min=3' in js,'Found Posts do not consistently require at least three secret details.')
# Navigation / information
for label in ['Create Post','Lost Post','Found Post','My Post','My Matches','My Claims','Claims Received','Profile']:
    check(label in html, f'Missing user navigation label: {label}')
check('About' in html and 'Privacy Policy' in html,'Information pages missing from dashboard markup.')
check('data-public="about"' in html and 'data-public="privacy"' in html,'Public Dashboard About / Privacy links missing.')
check('data-route="about"' in html and 'data-route="privacy"' in html,'User Dashboard About / Privacy links missing.')
# Staff authentication / authorization
check(all(f'data-auth="{mode}"' in html for mode in ['admin','moderator','login','register']),'One or more of the four public account navigation entries are missing.')
check('data-auth="staff"' not in html and '/auth/admin-login' in js and '/auth/moderator-login' in js,'Separate Admin/Moderator login portals missing.')
check('@PostMapping("/auth/staff-login")' not in controller,'Legacy combined staff-login endpoint is still enabled.')
check('requiredRole.equals(foundRole)' in controller and 'authenticate(body,"ADMIN",req)' in controller and 'authenticate(body,"MODERATOR",req)' in controller,'Backend role-specific login checks missing.')
check('password.isEmpty()||password.length()>128' in controller and 'strongPassword' not in controller,'Password complexity rule remains enabled.')
check("account_role) VALUES(?,?,?,?,?,'USER')" in controller,'Public registration may be able to set privileged roles.')
check('requireAdmin(u)' in controller and 'requireStaff(u)' in controller and 'requireMember(user(userId))' in controller,'Backend staff/member authorization checks missing.')
check('LOSTLINK_BOOTSTRAP_ADMIN_PASSWORD' in (ROOT/'backend/src/main/java/com/lostlink/config/BootstrapStaffInitializer.java').read_text(encoding='utf-8'),'Privileged bootstrap flow missing.')
check('auth_login_attempts' in schema and 'ip_address' in schema and 'INTERVAL 15 MINUTE' in controller,'Login-attempt lockout missing.')
# Map and privacy
check('id="choose-location"' in js and '⌖ Location' in js and 'openMapPicker' in js and 'L.tileLayer' in js,'Interactive Leaflet / OSM location selector missing.')
check('type="hidden" name="latitude"' in js and 'type="hidden" name="longitude"' in js,'Map coordinates are not hidden form fields.')
check('type="number" name="latitude"' not in js and 'type="number" name="longitude"' not in js,'Manual coordinate inputs remain visible.')
check('coordinate(data.get("latitude")' in controller and 'coordinate(data.get("longitude")' in controller,'Backend does not require selected map coordinates.')
check('latitude' not in controller[controller.index('private Map<String,Object> postSummary'):controller.index('@GetMapping("/posts/{postId}/suggestions")')].lower(),'My Post summary exposes exact coordinates.')
check('probability' not in js.lower() and 'rawlogit' not in js.lower(),'Model scores are exposed in the browser UI.')
check('stream().limit(5)' in controller,'MIRA-Net result is not limited to Top 5.')
# Matching model
check('MIRA-Net' in js and 'MIRA-Net' in ml,'MIRA-Net name missing.')
check('no_image' in ml and 'image_features_enabled' in ml and '0.0,  # image_modality_available' in ml,'No-image model path is not explicit.')
check('MIRA_Net_v2_Final_Synthetic_Release_20261203' in readme,'Approved model release ID missing from docs.')
check('synthetic' in readme.lower(),'Synthetic benchmark limitation is not documented.')
check('DC-Precheck' not in controller and 'DC-Precheck' not in js,'DC-Precheck integration text/code found.')
check('lostlink_new' in schema and 'lostlink_new' in (ROOT/'backend/src/main/resources/application.yml').read_text(encoding='utf-8'),'Fresh database name is not consistent.')
check(not (ROOT/'backend/src/main/java/com/lostlink/config/DemoDataInitializer.java').exists(),'Old demo data initializer remains.')
# Demo credentials / artifacts
for secret in ['demo@lostlink.local','LostLinkDemo!23','Local demo access','Use demo account']:
    check(secret not in html+js+readme, f'Demo credential/copy remains: {secret}')
# Category dataset
seed=(ROOT/'database/seed-reference-data.sql').read_text(encoding='utf-8')
cat_count=len(re.findall(r"INSERT INTO categories\(id,name,sort_order\)",seed))
sub_count=len(re.findall(r"INSERT INTO subcategories\(id,category_id,name,sort_order,is_other\)",seed))
template_count=len(re.findall(r"INSERT INTO secret_detail_templates\(",seed))
check(cat_count==19,f'Expected 19 categories, found {cat_count}.')
check(sub_count==272,f'Expected 272 subcategories, found {sub_count}.')
check(template_count==2438,f'Expected 2,438 secret templates, found {template_count}.')
# Check exact checkpoint hash
manifest=json.loads((ROOT/'mira_net/release_manifest.json').read_text(encoding='utf-8'))
model=ROOT/'mira_net/model/model_state.pt'
actual=hashlib.sha256(model.read_bytes()).hexdigest()
check(actual==manifest['checkpoint_sha256'],'MIRA-Net checkpoint hash does not match the release manifest.')
check(actual=='9f15c5fbbe7a01560055fc05d7a01f2396ba62c2df020243123572452925a69e','MIRA-Net checkpoint is not the approved release checkpoint.')
integration_manifest=json.loads((ROOT/'mira_net/release_manifest.json').read_text(encoding='utf-8'))
architecture_hash=hashlib.sha256((ROOT/'mira_net/source/model.py').read_bytes()).hexdigest()
check(integration_manifest['architecture']=='source/model.py' and architecture_hash==integration_manifest['architecture_sha256'],'MIRA-Net architecture hash mismatch.')
official=json.loads((ROOT/'mira_net/official_release_manifest.json').read_text(encoding='utf-8'))
official_files={x['path']:x['sha256'] for x in official['files']}
for rel,official_rel in [('model/calibration.json','model/calibration.json'),('model/training_config.json','model/training_config.json'),('source/model.py','source/model.py')]:
    digest=hashlib.sha256((ROOT/'mira_net'/rel).read_bytes()).hexdigest()
    check(digest==official_files.get(official_rel),f'MIRA-Net artifact differs from official release: {rel}.')
# No cached build artifacts
for p in ROOT.rglob('*'):
    if p.is_dir() and p.name in {'__pycache__','.venv','target','.pytest_cache'}:
        errors.append(f'Unexpected generated directory in package: {p.relative_to(ROOT)}')
    if p.is_file() and p.suffix in {'.pyc','.pyo'}:
        errors.append(f'Unexpected bytecode in package: {p.relative_to(ROOT)}')
if errors:
    print('PACKAGE VERIFICATION: FAIL')
    for e in errors: print(' -',e)
    sys.exit(1)
print('PACKAGE VERIFICATION: PASS')
print(f'Categories: {cat_count}; subcategories: {sub_count}; secret templates: {template_count}')
print(f'MIRA-Net checkpoint SHA-256: {actual}')
print('Privacy, navigation, staff roles, map selection and claim workflow checks: PASS')
