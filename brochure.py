'''
Breast cancer awareness brochure, shown in a pop-up dialog from app.py.

Content is plain HTML so it can be styled like a folded print brochure:
a cover band, then one "page" per tab. Keep every HTML string free of blank
lines and 4-space indents, or Streamlit's markdown parser turns it into text.
'''
import streamlit as st

STYLE = """
<style>
div[role="dialog"] { background: var(--bg); border-radius: 16px; }
div[role="dialog"] h2 { font-family: var(--serif); font-weight: 600; }

.bro-cover {
    display: flex; align-items: center; gap: 1.2rem; padding: 1.2rem 1.4rem; border-radius: 14px;
    background: linear-gradient(120deg, #f7ecec 0%, #fbf3f1 60%, #fafaf8 100%); border: 1px solid #efdcdc;
}
.bro-cover svg { flex: none; width: 54px; height: auto; }
.bro-kicker { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--red); }
.bro-head { font-family: var(--serif); font-size: 1.7rem; font-weight: 600; line-height: 1.15; color: var(--ink); margin: 0.15rem 0 0.3rem; }
.bro-lede { font-size: 0.9rem; line-height: 1.55; color: var(--ink-2); }

.bro-page { padding-top: 0.4rem; }
.bro-intro { font-family: var(--serif); font-size: 1.05rem; line-height: 1.6; color: var(--ink); margin-bottom: 1rem; }
.bro-folds { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; border: 1px solid var(--line); border-radius: 12px; background: var(--card); overflow: hidden; }
.bro-folds.two { grid-template-columns: repeat(2, 1fr); }
.bro-fold { padding: 1rem 1.1rem 1.1rem; border-left: 1px dashed var(--line); }
.bro-fold:first-child { border-left: none; }
.bro-fold h4 { font-family: var(--serif); font-size: 1.05rem; font-weight: 600; color: var(--ink); margin: 0 0 0.45rem; padding: 0; }
.bro-fold p, .bro-fold li { font-size: 0.86rem; line-height: 1.55; color: var(--ink-2); }
.bro-fold ul { padding-left: 1.1rem; margin: 0; }
.bro-fold li { margin-bottom: 0.3rem; }
.bro-fold.accent { background: var(--red-soft); }
.bro-fold.calm { background: var(--blue-soft); }
.bro-stat { font-family: var(--serif); font-size: 2.2rem; font-weight: 600; color: var(--red); line-height: 1; margin: 0.2rem 0 0.3rem; }
.bro-stat-label { font-size: 0.82rem; line-height: 1.45; color: var(--ink-2); margin-bottom: 0.9rem; }

.bro-signs { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; }
.bro-sign { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 0.8rem 0.85rem; }
.bro-sign b { display: block; font-family: var(--serif); font-size: 1.15rem; color: var(--red); margin-bottom: 0.25rem; }
.bro-sign span { font-size: 0.84rem; line-height: 1.45; color: var(--ink); }

.bro-steps { list-style: none; padding: 0; margin: 0; counter-reset: step; }
.bro-steps li { counter-increment: step; position: relative; padding: 0.15rem 0 0.75rem 2.1rem; }
.bro-steps li::before {
    content: counter(step); position: absolute; left: 0; top: 0.05rem; width: 1.45rem; height: 1.45rem; border-radius: 50%;
    display: grid; place-items: center; font-family: var(--serif); font-size: 0.8rem; font-weight: 600;
    color: #fff; background: var(--red);
}

.bro-path { display: flex; gap: 0.4rem; margin-top: 1rem; }
.bro-path div { flex: 1; text-align: center; font-size: 0.8rem; line-height: 1.35; padding: 0.6rem 0.4rem; border-radius: 10px; background: var(--card); border: 1px solid var(--line); color: var(--ink-2); }
.bro-path div.here { border-color: var(--red); background: var(--red-soft); color: var(--red); font-weight: 600; }
.bro-path-cap { font-size: 0.78rem; color: var(--muted); margin-top: 0.4rem; }

.bro-myths { display: grid; gap: 0.55rem; }
.bro-myth { display: grid; grid-template-columns: 1fr 1.4fr; background: var(--card); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.bro-myth > div { padding: 0.75rem 1rem; font-size: 0.86rem; line-height: 1.5; }
.bro-myth .m { color: var(--muted); text-decoration: line-through; text-decoration-color: rgba(168, 52, 63, 0.5); border-right: 1px dashed var(--line); }
.bro-myth .f { color: var(--ink); }
.bro-myth .f b { color: var(--blue); }

.bro-note { margin-top: 1rem; font-size: 0.82rem; line-height: 1.5; color: #8a5a00; background: #fbf5e6; border-radius: 8px; padding: 0.55rem 0.8rem; }
.bro-foot { margin-top: 1.1rem; padding-top: 0.7rem; border-top: 1px solid var(--line); font-size: 0.72rem; line-height: 1.5; color: var(--muted); }

/* the pop-up trigger, top right of the results column */
.st-key-guide .stButton { display: flex; justify-content: flex-end; }
.st-key-guide button {
    background: var(--red-soft) !important; border: 1px solid #efdcdc !important; border-radius: 99px !important;
    min-height: 2.3rem !important; padding: 0 1rem !important; transition: background 0.15s ease, transform 0.15s ease;
}
.st-key-guide button p, .st-key-guide button span { color: var(--red) !important; font-size: 0.85rem !important; font-weight: 500; }
.st-key-guide button:hover { background: #f1dede !important; transform: translateY(-1px); }

@media (max-width: 760px) {
    .bro-folds, .bro-folds.two { grid-template-columns: 1fr; }
    .bro-fold { border-left: none; border-top: 1px dashed var(--line); }
    .bro-fold:first-child { border-top: none; }
    .bro-signs { grid-template-columns: repeat(2, 1fr); }
    .bro-myth { grid-template-columns: 1fr; }
    .bro-myth .m { border-right: none; border-bottom: 1px dashed var(--line); }
    .bro-path { flex-wrap: wrap; }
    .bro-path div { flex: 1 1 40%; }
    .bro-head { font-size: 1.35rem; }
}
</style>
"""

RIBBON_SVG = (
    '<svg viewBox="0 0 60 90" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M30 6 C 18 6, 12 16, 16 28 L 44 84 L 54 74 L 34 36" fill="#c4505b" stroke="#8f2a34" '
    'stroke-width="1.5" stroke-linejoin="round"/>'
    '<path d="M30 6 C 42 6, 48 16, 44 28 L 16 84 L 6 74 L 26 36" fill="#a8343f" stroke="#8f2a34" '
    'stroke-width="1.5" stroke-linejoin="round"/>'
    '<path d="M30 6 C 22 6, 19 13, 21 21 L 30 38 L 39 21 C 41 13, 38 6, 30 6 Z" fill="#fafaf8" '
    'stroke="#8f2a34" stroke-width="1.5"/></svg>')

COVER = (
    '<div class="bro-cover">' + RIBBON_SVG +
    '<div><div class="bro-kicker">Breast cancer awareness</div>'
    '<div class="bro-head">Know your normal. Notice changes. Get checked.</div>'
    '<div class="bro-lede">A short guide to what breast cancer is, the signs to look for, and why '
    'finding it early makes such a difference.</div></div></div>')


def _folds(*folds, two=False):
    return '<div class="bro-folds{}">{}</div>'.format(" two" if two else "", "".join(folds))


def _fold(title, body, tone=""):
    return f'<div class="bro-fold {tone}"><h4>{title}</h4>{body}</div>'


def _ul(*items):
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


NATURE = (
    '<div class="bro-page">'
    '<div class="bro-intro">Breast cancer starts when cells in the breast begin to grow out of control. '
    'It is the most common cancer in women worldwide, and when it is found early it is one of the most '
    'treatable.</div>' +
    _folds(
        _fold("What it is",
              "<p>Most breast cancers begin in the <b>ducts</b> that carry milk to the nipple, or in the "
              "<b>lobules</b> that make milk. Cancer cells can spread to the lymph nodes under the arm "
              "and, later, to other parts of the body.</p>"
              "<p>Not every lump is cancer: most breast lumps turn out to be benign (not cancer).</p>"),
        _fold("By the numbers",
              '<div class="bro-stat">2.3M</div><div class="bro-stat-label">women were diagnosed with breast '
              'cancer worldwide in 2022 (WHO).</div>'
              '<div class="bro-stat">1%</div><div class="bro-stat-label">or fewer of cases occur in men. '
              'Men can get breast cancer too.</div>', "accent"),
        _fold("Why early matters",
              '<div class="bro-stat" style="color:var(--blue)">99%</div><div class="bro-stat-label">5-year '
              'relative survival when the cancer is found while still only in the breast (American Cancer '
              'Society, US data).</div>'
              "<p>Smaller tumours are easier to treat, often with less intensive treatment.</p>", "calm"),
    ) +
    '<div style="height:0.8rem"></div>' +
    _folds(
        _fold("Main types", _ul(
            "<b>DCIS</b> (ductal carcinoma in situ): abnormal cells still inside the duct, stage 0",
            "<b>Invasive ductal carcinoma:</b> the most common type, about 8 in 10 invasive cases",
            "<b>Invasive lobular carcinoma:</b> starts in the lobules",
            "Rarer forms include <b>inflammatory</b> breast cancer and Paget disease of the nipple",
        )),
        _fold("Subtypes guide treatment", _ul(
            "<b>Hormone receptor-positive:</b> fed by oestrogen or progesterone, the most common",
            "<b>HER2-positive:</b> makes too much of a growth protein called HER2",
            "<b>Triple-negative:</b> none of the above; tends to grow faster",
        )),
        _fold("Stages 0 to IV", _ul(
            "<b>0:</b> confined to the duct",
            "<b>I to II:</b> small tumour, may reach nearby lymph nodes",
            "<b>III:</b> larger, or in many lymph nodes",
            "<b>IV:</b> spread to distant organs such as bone, lung or liver",
        ), "accent"),
    ) + '</div>')

CAUSES = (
    '<div class="bro-page">'
    '<div class="bro-intro">Breast cancer is caused by changes (mutations) in the DNA of breast cells '
    'that let them divide without stopping. Most of these changes build up during a lifetime; only '
    'about 5 to 10 in 100 cases come from a gene change inherited from a parent. There is usually no '
    'single cause, but some things raise the risk.</div>' +
    _folds(
        _fold("Risk factors you cannot change", _ul(
            "Being female, and getting older (most cases are found after age 50)",
            "A close relative (mother, sister, daughter) who had breast or ovarian cancer",
            "Inherited gene changes such as <b>BRCA1</b> and <b>BRCA2</b>",
            "Dense breast tissue",
            "Periods starting before 12 or menopause after 55",
            "Earlier radiation therapy to the chest",
        )),
        _fold("Risk factors linked to lifestyle", _ul(
            "Drinking alcohol",
            "Being overweight, especially after menopause",
            "Not being physically active",
            "Combined hormone therapy after menopause",
            "Having a first child after 30, or no children",
            "Smoking",
        ), "accent"),
        two=True,
    ) +
    '<div class="bro-note">A risk factor raises the chance of getting a disease, but it does not mean '
    'you will get it. Many people diagnosed have no risk factor other than being female and getting '
    'older.</div></div>')

SIGNS = [
    ("01", "A new lump or hard knot in the breast or underarm"),
    ("02", "Swelling, warmth or thickening of part of the breast"),
    ("03", "Dimpling or puckering of the skin, like orange peel"),
    ("04", "A change in the size or shape of one breast"),
    ("05", "A nipple that turns inward or changes position"),
    ("06", "Discharge from the nipple that is not breast milk, especially if bloody"),
    ("07", "Red, scaly, flaky or irritated skin on the nipple or breast"),
    ("08", "Pain in one spot that does not go away"),
]

WARNING = (
    '<div class="bro-page">'
    '<div class="bro-intro">Breast cancer often causes no symptoms at first, which is why screening '
    'matters. When there are signs, these are the ones to watch for:</div>'
    '<div class="bro-signs">' +
    "".join(f'<div class="bro-sign"><b>{n}</b><span>{text}</span></div>' for n, text in SIGNS) +
    '</div><div class="bro-note"><b>Noticed a change?</b> Most changes are caused by something other '
    'than cancer, but every new change deserves a check. See a doctor rather than waiting for your '
    'next screening.</div></div>')

PREVENTION = (
    '<div class="bro-page">'
    '<div class="bro-intro">There is no sure way to prevent breast cancer, but you can lower your risk, '
    'and regular checks catch it early, when it is most treatable.</div>' +
    _folds(
        _fold("Healthy habits", _ul(
            "<b>Limit alcohol:</b> the less you drink, the lower the risk",
            "<b>Stay at a healthy weight,</b> especially after menopause",
            "<b>Keep active:</b> for example 150 minutes of brisk walking a week",
            "<b>Breastfeed</b> if you can; it lowers risk slightly",
            "<b>Don't smoke</b>",
        )),
        _fold("If your risk is high",
              "<p>People with a strong family history or a BRCA gene change can ask their doctor about:</p>" +
              _ul("Genetic counselling and testing",
                  "Earlier and more frequent screening, sometimes with MRI",
                  "Medicines that lower risk, such as tamoxifen",
                  "Preventive surgery, for those at very high risk"), "calm"),
        _fold("Find it early",
              "<p>Screening and knowing your own body do not stop cancer forming, but they find it "
              "while it is small. See the <b>Early detection</b> and <b>Self-exam</b> pages.</p>",
              "accent"),
    ) + '</div>')

TREATMENT = (
    '<div class="bro-page">'
    '<div class="bro-intro"><b>Can it be cured?</b> Yes, often. Most breast cancers found at an early '
    'stage are cured with treatment. Cancer that has spread to distant organs (stage IV) usually cannot '
    'be cured, but treatment can control it, and many people live with it for years.</div>' +
    _folds(
        _fold("Local treatment", _ul(
            "<b>Surgery:</b> a lumpectomy removes the tumour and a margin of tissue; a mastectomy "
            "removes the whole breast. Nearby lymph nodes are often checked too.",
            "<b>Radiation therapy:</b> high-energy rays kill cancer cells left after surgery.",
        )),
        _fold("Whole-body treatment", _ul(
            "<b>Chemotherapy:</b> drugs that kill fast-growing cells",
            "<b>Hormone therapy:</b> blocks oestrogen in hormone receptor-positive cancer",
            "<b>Targeted therapy:</b> such as drugs that attack HER2",
            "<b>Immunotherapy:</b> helps the immune system fight some triple-negative cancers",
        ), "calm"),
        _fold("A plan for each person",
              "<p>A team of doctors chooses the treatment from the cancer's type, subtype and stage, and "
              "from the person's health and wishes. Most people have more than one kind of "
              "treatment.</p><p>Support from family, counsellors and survivor groups is part of care "
              "too.</p>", "accent"),
    ) + '</div>')

SCREENING = (
    '<div class="bro-page">'
    '<div class="bro-intro">Screening looks for cancer before there are any symptoms, when it is '
    'smallest and easiest to treat.</div>' +
    _folds(
        _fold("Mammogram",
              "<p>A low-dose X-ray of the breast and the main screening test. Many guidelines, such as the "
              "US Preventive Services Task Force (2024), advise a mammogram <b>every 2 years from age 40 "
              "to 74</b>.</p>"),
        _fold("Ultrasound and MRI",
              "<p>Used to look more closely at a change, or added to screening for people with dense "
              "breasts or a high inherited risk.</p>"),
        _fold("Higher risk?",
              "<p>If breast cancer runs in your family or you carry a BRCA gene change, ask your doctor "
              "about starting screening earlier. Guidelines differ between countries.</p>", "accent"),
    ) +
    '<div class="bro-path">'
    '<div>Change noticed or screening finding</div><div>Imaging: mammogram or ultrasound</div>'
    '<div class="here">Biopsy: cells sampled, for example by fine-needle aspirate</div>'
    '<div>Lab report and diagnosis</div></div>'
    '<div class="bro-path-cap">Where this app fits: Mammosa works with measurements taken from cells at '
    'the biopsy step. It is a learning tool, never a substitute for a pathologist.</div></div>')

SELF_EXAM = (
    '<div class="bro-page">'
    '<div class="bro-intro">Getting to know how your breasts normally look and feel makes it easier to '
    'spot a change. Check once a month, a few days after your period ends, or on the same date each '
    'month if you no longer have periods.</div>' +
    _folds(
        _fold("In front of a mirror",
              '<ol class="bro-steps"><li>Arms at your sides: look for changes in size, shape, skin or '
              'nipples.</li><li>Raise your arms overhead and look again.</li><li>Press your hands on '
              'your hips to tighten the chest muscles and look once more.</li></ol>'),
        _fold("In the shower",
              '<ol class="bro-steps"><li>Soapy skin makes it easier to feel.</li><li>Use the flat pads '
              'of your three middle fingers.</li><li>Move in small circles over the whole breast and '
              'up into the armpit.</li></ol>'),
        _fold("Lying down",
              '<ol class="bro-steps"><li>Place a pillow under your right shoulder and your right arm '
              'behind your head.</li><li>Use your left hand to check the right breast with light, '
              'medium, then firm pressure.</li><li>Cover from collarbone to bra line, armpit to '
              'breastbone. Switch sides.</li></ol>', "accent"),
    ) +
    '<div class="bro-note">A self-exam does not replace a mammogram. It helps you notice changes '
    'between screenings.</div></div>')

MYTHS = [
    ("Finding a lump means I have cancer.",
     "<b>Most lumps are not cancer.</b> Cysts and fibroadenomas are common, but any new lump should "
     "still be checked."),
    ("No one in my family had it, so I am safe.",
     "<b>Most people diagnosed have no family history.</b> Being female and getting older are the "
     "biggest risk factors."),
    ("Only women get breast cancer.",
     "<b>Men can get it too,</b> although it is rare. Men should also report a lump or nipple change."),
    ("Deodorants and underwire bras cause breast cancer.",
     "<b>Research has not found a link</b> between either of these and breast cancer."),
    ("Mammograms make cancer spread.",
     "<b>The radiation dose is very low,</b> and the benefit of finding cancer early far outweighs it. "
     "The compression does not spread cancer."),
]

MYTHS_PAGE = (
    '<div class="bro-page">'
    '<div class="bro-intro">Myths can keep people from getting checked. Here are some common ones.</div>'
    '<div class="bro-myths">' +
    "".join(f'<div class="bro-myth"><div class="m">{myth}</div><div class="f">{fact}</div></div>'
            for myth, fact in MYTHS) +
    '</div></div>')

FOOTER = (
    '<div class="bro-foot">This guide is for general awareness and does not replace advice from a '
    'doctor or nurse. If you notice a change in your breasts, get it checked. Sources: World Health '
    'Organization breast cancer fact sheet; American Cancer Society; US National Cancer Institute; '
    'US Preventive Services Task Force (2024).</div>')

PAGES = [
    ("Nature", NATURE),
    ("Causes", CAUSES),
    ("Warning signs", WARNING),
    ("Prevention", PREVENTION),
    ("Early detection", SCREENING),
    ("Self-exam", SELF_EXAM),
    ("Treatment and cure", TREATMENT),
    ("Myths", MYTHS_PAGE),
]


@st.dialog("Breast cancer awareness", width="large")
def show_brochure():
    st.markdown(COVER, unsafe_allow_html=True)
    tabs = st.tabs([name for name, _ in PAGES])
    for tab, (_, page) in zip(tabs, PAGES):
        tab.markdown(page, unsafe_allow_html=True)
    st.markdown(FOOTER, unsafe_allow_html=True)


def brochure_button():
    '''The pill that opens the brochure. Call it where the trigger should appear.'''
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="guide"):
        if st.button("Breast cancer awareness guide", icon=":material/auto_stories:", key="open_guide"):
            show_brochure()
