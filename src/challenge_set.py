"""Dataset C -- the Persian TTS challenge set (spec §4.C).

A controlled, text-only benchmark of ~300 sentences probing phenomena that
Persian synthesis is known to get wrong. Every sentence is newly authored for
this benchmark, so none can appear in any system's training data.

This set is **evaluation-only**: it must never be used to train, fine-tune, or
tune inference hyperparameters (spec §4.C, §18.10).

Orthographic conventions used deliberately:
* ``‌`` (ZWNJ / half-space) appears in the ``halfspace`` category and in
  ordinary words elsewhere, exactly as correct Persian typography requires.
* Persian digits (۰-۹), Arabic-Indic digits (٠-٩), and Latin digits all appear,
  because a Persian TTS front-end must read all three.
* Both Persian (ی/ک) and Arabic (ي/ك) letter forms appear in the ``arabic``
  category to test confusable handling.

Each entry is ``(category, text, difficulty, notes)``.
"""

from __future__ import annotations

ZWNJ = "‌"

CHALLENGE: list[tuple[str, str, str, str]] = []


def _add(cat: str, items: list[tuple[str, str, str]]) -> None:
    for text, diff, note in items:
        CHALLENGE.append((cat, text, diff, note))


# --- 1. everyday and news-style (40) ----------------------------------------
_add("everyday_news", [
    ("امروز هوا بسیار مطبوع و دلپذیر است.", "easy", "simple declarative"),
    ("قطار ساعت هفت صبح از ایستگاه حرکت می‌کند.", "easy", "time + motion verb"),
    ("وزیر اقتصاد در نشست خبری امروز از برنامه‌های جدید خبر داد.", "medium", "news register"),
    ("بارش برف در استان‌های شمالی کشور ادامه دارد.", "easy", "weather bulletin"),
    ("کتابخانه‌ی مرکزی شهر از فردا بازگشایی می‌شود.", "medium", "ezafe + passive"),
    ("مردم برای شرکت در انتخابات به پای صندوق‌های رأی رفتند.", "medium", "hamza + plural"),
    ("تیم ملی فوتبال ایران در بازی دوستانه به پیروزی رسید.", "easy", "sports news"),
    ("قیمت مسکن در مناطق مرکزی شهر افزایش یافته است.", "medium", "present perfect"),
    ("دانشجویان امروز در سالن اجتماعات گرد هم آمدند.", "easy", "compound verb"),
    ("پزشکان توصیه می‌کنند روزانه آب کافی بنوشید.", "easy", "advice register"),
    ("این پروژه با همکاری چند شرکت خصوصی اجرا شد.", "easy", "passive past"),
    ("خبرگزاری رسمی از توافق دو کشور خبر داد.", "medium", "news attribution"),
    ("ترافیک سنگین در بزرگراه‌های پایتخت گزارش شده است.", "medium", "compound noun"),
    ("کارگران کارخانه خواستار افزایش دستمزد شدند.", "medium", "formal register"),
    ("نمایشگاه کتاب امسال با استقبال گسترده‌ای روبه‌رو شد.", "hard", "ZWNJ in روبه‌رو"),
    ("مدرسه‌ها به دلیل آلودگی هوا تعطیل اعلام شدند.", "medium", "causal clause"),
    ("او هر روز صبح در پارک نزدیک خانه می‌دود.", "easy", "habitual present"),
    ("سازمان هواشناسی نسبت به وزش باد شدید هشدار داد.", "medium", "institutional name"),
    ("برنامه‌ی تلویزیونی شب گذشته بیننده‌های زیادی داشت.", "medium", "ezafe + plural"),
    ("محصولات کشاورزی این منطقه به خارج از کشور صادر می‌شود.", "medium", "long NP"),
    ("در جلسه‌ی امروز درباره‌ی بودجه‌ی سال آینده گفت‌وگو شد.", "hard", "three ezafes + ZWNJ"),
    ("بیمارستان جدید با ظرفیت دویست تخت افتتاح شد.", "medium", "number in words"),
    ("او نامه را روی میز گذاشت و از اتاق بیرون رفت.", "easy", "coordinated clauses"),
    ("گزارش‌ها حاکی از بهبود وضعیت اقتصادی است.", "medium", "Arabic-origin حاکی"),
    ("همسایه‌ها برای کمک به خانواده‌ی آسیب‌دیده جمع شدند.", "hard", "multiple ZWNJ"),
    ("فروشگاه از ساعت نه صبح تا نه شب باز است.", "easy", "opening hours"),
    ("دولت لایحه‌ی جدیدی به مجلس ارائه کرد.", "medium", "legislative register"),
    ("کودکان در حیاط مدرسه مشغول بازی بودند.", "easy", "past progressive"),
    ("این فیلم جوایز متعددی در جشنواره‌های جهانی دریافت کرد.", "medium", "cultural register"),
    ("راه‌آهن سراسری کشور در حال توسعه است.", "hard", "ZWNJ in راه‌آهن"),
    ("مسافران پرواز تهران مشهد در فرودگاه منتظر ماندند.", "medium", "city pair"),
    ("پژوهشگران روش تازه‌ای برای درمان این بیماری یافتند.", "medium", "ژ phoneme"),
    ("نرخ بیکاری در فصل بهار کاهش یافت.", "easy", "economic term"),
    ("او با لبخند به من نگاه کرد و چیزی نگفت.", "easy", "narrative"),
    ("شهرداری طرح تازه‌ای برای فضای سبز اعلام کرد.", "medium", "municipal register"),
    ("آموزش و پرورش تقویم سال تحصیلی را منتشر کرد.", "medium", "institution + و"),
    ("باران دیشب باعث آبگرفتگی چند خیابان شد.", "medium", "compound noun"),
    ("کارشناسان درباره‌ی پیامدهای این تصمیم اختلاف نظر دارند.", "hard", "abstract nouns"),
    ("مغازه‌های این خیابان تا دیروقت باز هستند.", "medium", "colloquial-leaning"),
    ("او پس از سال‌ها دوری به وطن بازگشت.", "medium", "literary register"),
])

# --- 2. questions (25) -------------------------------------------------------
_add("question", [
    ("حال شما چطور است؟", "easy", "formal yes/no-ish"),
    ("کجا می‌روی؟", "easy", "wh-question"),
    ("چرا دیروز به جلسه نیامدی؟", "medium", "why-question, negation"),
    ("این کتاب را از کجا خریدی؟", "easy", "wh + past"),
    ("آیا فردا تعطیل است؟", "easy", "آیا particle"),
    ("چند نفر در این جلسه شرکت کردند؟", "medium", "quantity question"),
    ("شما اهل کدام شهر هستید؟", "easy", "polite wh"),
    ("می‌توانی کمی بلندتر صحبت کنی؟", "medium", "modal request"),
    ("ساعت چند قرار داریم؟", "easy", "time question"),
    ("نظرت درباره‌ی این پیشنهاد چیست؟", "medium", "ezafe + چیست"),
    ("چه کسی این نامه را نوشته است؟", "medium", "who + perfect"),
    ("آیا تا به حال به اصفهان سفر کرده‌اید؟", "hard", "perfect + ZWNJ"),
    ("قیمت این محصول چقدر است؟", "easy", "price question"),
    ("چگونه می‌توانم با شما تماس بگیرم؟", "medium", "formal how"),
    ("مطمئنی که در را قفل کردی؟", "medium", "embedded clause"),
    ("کدام یک از این دو را ترجیح می‌دهی؟", "medium", "choice question"),
    ("چرا این‌قدر دیر کردی؟", "hard", "ZWNJ in این‌قدر"),
    ("منظورت را دقیق‌تر توضیح می‌دهی؟", "medium", "comparative + ZWNJ"),
    ("فکر می‌کنی این کار درست است؟", "easy", "opinion question"),
    ("چه ساعتی پرواز شما است؟", "medium", "time + ezafe"),
    ("آن مرد که کنار پنجره ایستاده کیست؟", "hard", "relative clause + کیست"),
    ("می‌دانی کلید را کجا گذاشته‌ام؟", "hard", "embedded wh + perfect"),
    ("برای رسیدن به میدان آزادی از کدام مسیر بروم؟", "hard", "long wh, place name"),
    ("چطور شد که نظرت عوض شد؟", "medium", "idiomatic question"),
    ("هنوز هم همان‌جا کار می‌کنی؟", "hard", "ZWNJ + still"),
])

# --- 3. exclamations and commands (20) --------------------------------------
_add("exclamation_command", [
    ("چه روز زیبایی!", "easy", "exclamative"),
    ("مواظب باش!", "easy", "urgent imperative"),
    ("عجب داستان جالبی!", "medium", "عجب exclamative"),
    ("لطفاً در را ببندید.", "easy", "polite imperative"),
    ("بس است دیگر!", "medium", "emphatic"),
    ("چقدر خوشحالم!", "easy", "emotion exclamative"),
    ("همین حالا بیا اینجا!", "medium", "urgent command"),
    ("وای! چه اتفاق بدی افتاد!", "medium", "interjection + exclamative"),
    ("آفرین! کارت عالی بود.", "easy", "praise"),
    ("خواهش می‌کنم آرام‌تر صحبت کنید.", "hard", "double ZWNJ, polite"),
    ("نه! این امکان ندارد!", "medium", "negation exclamative"),
    ("بایست!", "easy", "single-word command"),
    ("چه هوای دل‌انگیزی است!", "hard", "ZWNJ compound adjective"),
    ("زود باش، دیرمان شد!", "medium", "colloquial urgency"),
    ("ساکت باشید، جلسه شروع شد.", "medium", "command + statement"),
    ("باورم نمی‌شود!", "medium", "disbelief"),
    ("کمک! کسی اینجا نیست؟", "medium", "call + question"),
    ("خدا را شکر که سالم رسیدی!", "medium", "religious idiom"),
    ("هرگز این کار را تکرار نکن!", "medium", "emphatic prohibition"),
    ("چه بوی خوشی می‌آید!", "hard", "ezafe + exclamative"),
])

# --- 4. long and multi-clause (30) -------------------------------------------
_add("long_multiclause", [
    ("با وجود اینکه هوا بسیار سرد بود و باد شدیدی می‌وزید، مردم برای شرکت در مراسم "
     "در میدان اصلی شهر گرد هم آمدند و تا پایان برنامه آنجا ماندند.", "hard", "concessive + coordination"),
    ("پژوهشگران دانشگاه تهران در مطالعه‌ای که نتایج آن هفته‌ی گذشته منتشر شد نشان دادند "
     "که مصرف منظم میوه و سبزیجات می‌تواند خطر ابتلا به بیماری‌های قلبی را کاهش دهد.",
     "hard", "relative clause + long dependency"),
    ("اگر بخواهیم وضعیت اقتصادی کشور را به درستی تحلیل کنیم، باید عوامل متعددی از جمله "
     "نرخ تورم، میزان سرمایه‌گذاری خارجی و سیاست‌های پولی را همزمان در نظر بگیریم.",
     "hard", "conditional + enumeration"),
    ("کتابی که دیروز از کتابخانه امانت گرفتم و شب تا دیروقت مشغول خواندنش بودم، "
     "درباره‌ی تاریخ معماری ایران در دوران صفویه است.", "hard", "long subject NP"),
    ("در حالی که بسیاری از کارشناسان معتقدند این تصمیم به نفع تولید داخلی است، "
     "گروهی دیگر هشدار می‌دهند که ممکن است قیمت‌ها در کوتاه‌مدت افزایش یابد.",
     "hard", "contrastive, two viewpoints"),
    ("معلم پس از آنکه توضیحات کاملی درباره‌ی موضوع درس ارائه داد، از دانش‌آموزان خواست "
     "تا نظرات خود را بیان کنند و درباره‌ی آن بحث کنند.", "hard", "temporal subordination"),
    ("شرکتی که سال گذشته تأسیس شد و اکنون بیش از دویست کارمند دارد، قصد دارد "
     "شعبه‌ی جدیدی در شهر شیراز افتتاح کند.", "hard", "relative + intention"),
    ("هرچند تلاش زیادی برای حل این مشکل صورت گرفت، اما نتیجه‌ی نهایی آن‌طور که "
     "انتظار می‌رفت رضایت‌بخش نبود.", "hard", "concessive + negation"),
    ("مسافرانی که قصد سفر به مناطق شمالی کشور را دارند باید توجه داشته باشند که "
     "به دلیل بارش شدید باران برخی جاده‌ها مسدود شده است.", "hard", "advisory, long"),
    ("این پروژه که با همکاری چند دانشگاه معتبر و با حمایت مالی وزارت علوم اجرا می‌شود، "
     "قرار است تا پایان سال آینده به نتیجه برسد.", "hard", "passive + deadline"),
    ("وقتی به خانه رسیدم متوجه شدم که کلید را در محل کار جا گذاشته‌ام و مجبور شدم "
     "تا رسیدن همسرم بیرون منتظر بمانم.", "hard", "narrative chain"),
    ("برای اینکه بتوانیم کیفیت آموزش را ارتقا دهیم، لازم است هم به تربیت معلمان توجه کنیم "
     "و هم امکانات مدارس را بهبود بخشیم.", "hard", "purpose + correlative"),
    ("گزارشی که امروز منتشر شد نشان می‌دهد که میزان مصرف انرژی در بخش خانگی "
     "نسبت به سال گذشته حدود دوازده درصد افزایش یافته است.", "hard", "statistic in long clause"),
    ("او که سال‌ها در خارج از کشور زندگی کرده بود، پس از بازگشت تصمیم گرفت "
     "تجربیات خود را در اختیار جوانان قرار دهد.", "hard", "biographical"),
    ("با توجه به اینکه تعداد متقاضیان بسیار بیشتر از ظرفیت موجود است، "
     "سازمان مربوطه اعلام کرد که ثبت‌نام در چند مرحله انجام خواهد شد.", "hard", "causal + future"),
    ("درختانی که در این پارک کاشته شده‌اند بیش از پنجاه سال قدمت دارند و "
     "بسیاری از آن‌ها در فهرست میراث طبیعی شهر ثبت شده‌اند.", "hard", "relative + perfect passive"),
    ("اگرچه فناوری‌های نوین زندگی را آسان‌تر کرده‌اند، اما استفاده‌ی بیش از حد از آن‌ها "
     "می‌تواند بر سلامت جسمی و روانی افراد تأثیر منفی بگذارد.", "hard", "concessive + hamza"),
    ("مدیر مدرسه در جلسه‌ای که با حضور اولیای دانش‌آموزان برگزار شد، درباره‌ی برنامه‌های "
     "آموزشی سال جدید توضیح داد و به پرسش‌های آنان پاسخ گفت.", "hard", "multi ezafe chain"),
    ("کسانی که در این آزمون پذیرفته می‌شوند باید مدارک خود را حداکثر تا دو هفته "
     "پس از اعلام نتایج به دفتر مرکزی تحویل دهند.", "hard", "conditional deadline"),
    ("در سال‌های اخیر توجه به محیط زیست افزایش یافته و بسیاری از شهرها "
     "برنامه‌هایی برای کاهش آلودگی هوا و گسترش حمل و نقل عمومی اجرا کرده‌اند.", "hard", "trend + enumeration"),
    ("نویسنده در این رمان کوشیده است تصویری واقعی از زندگی مردم عادی ارائه دهد "
     "و به همین دلیل اثر او مورد توجه منتقدان قرار گرفته است.", "hard", "literary criticism"),
    ("هنگامی که زلزله رخ داد، بسیاری از ساکنان ساختمان خواب بودند و تنها "
     "چند ثانیه فرصت داشتند تا خود را به فضای باز برسانند.", "hard", "emergency narrative"),
    ("این دستگاه که برای نخستین بار در کشور تولید شده است می‌تواند "
     "مصرف آب در بخش کشاورزی را تا سی درصد کاهش دهد.", "hard", "technical claim"),
    ("با آنکه بارها درباره‌ی این موضوع گفت‌وگو کرده بودیم، باز هم "
     "نتوانستیم به توافقی که مورد قبول همه باشد دست پیدا کنیم.", "hard", "ZWNJ + negation"),
    ("سازمان جهانی بهداشت اعلام کرد که برای پیشگیری از شیوع بیماری‌های واگیردار "
     "رعایت بهداشت فردی و واکسیناسیون به موقع اهمیت بسیار زیادی دارد.", "hard", "health authority"),
    ("در طول سال‌هایی که در آن شهر زندگی می‌کردم، دوستان بسیاری پیدا کردم "
     "که هنوز هم پس از گذشت سال‌ها با آن‌ها در ارتباط هستم.", "hard", "long temporal"),
    ("کارشناسان معتقدند که بدون اصلاح ساختار مدیریتی و افزایش شفافیت، "
     "هیچ برنامه‌ی اصلاحی نمی‌تواند به نتیجه‌ی مطلوب برسد.", "hard", "conditional negative"),
    ("پس از بررسی‌های فراوان و مشورت با متخصصان مختلف، سرانجام تصمیم گرفتیم "
     "که طرح اولیه را کنار بگذاریم و از ابتدا شروع کنیم.", "hard", "decision narrative"),
    ("موزه‌ی ملی که در مرکز شهر واقع شده است، مجموعه‌ای ارزشمند از آثار باستانی را "
     "در خود جای داده و همه‌روزه پذیرای بازدیدکنندگان است.", "hard", "cultural, ZWNJ"),
    ("اگر امروز برای آینده برنامه‌ریزی نکنیم، فردا با مشکلاتی روبه‌رو خواهیم شد "
     "که حل کردن آن‌ها بسیار دشوارتر و پرهزینه‌تر خواهد بود.", "hard", "conditional future"),
])

# --- 5. short ambiguous (20) -------------------------------------------------
_add("short_ambiguous", [
    ("شیر", "hard", "homograph: lion / milk / tap"),
    ("سیر", "hard", "homograph: garlic / satiated / travel"),
    ("کرم", "hard", "homograph: worm / cream / generosity"),
    ("مرد", "hard", "homograph: man / died"),
    ("برد", "hard", "homograph: won / carried"),
    ("گل", "hard", "homograph: flower / mud / goal"),
    ("کشت", "hard", "homograph: killed / cultivation"),
    ("روان", "hard", "homograph: psyche / flowing"),
    ("چنگ", "medium", "harp / claw"),
    ("بار", "hard", "load / time(s) / bar"),
    ("خوش آمدی", "easy", "short greeting"),
    ("نه", "medium", "no / nine -- pure short-vowel ambiguity"),
    ("سر", "hard", "head / secret / end"),
    ("پر", "hard", "feather / full"),
    ("کار", "easy", "work"),
    ("ملک", "hard", "property / king / angel (short vowels)"),
    ("علم", "hard", "knowledge / flag (short vowels)"),
    ("دم", "hard", "tail / breath / moment"),
    ("رشت", "medium", "city name, short"),
    ("قم", "medium", "city name, single syllable"),
])

# --- 6. ezafe constructions (20) ---------------------------------------------
_add("ezafe", [
    ("کتابِ من روی میز است.", "medium", "explicit ezafe diacritic"),
    ("خانه‌ی پدربزرگ در روستا قرار دارد.", "medium", "ye-ezafe after vowel"),
    ("مدیر شرکت بزرگ صنعتی امروز آمد.", "hard", "ezafe chain, unmarked"),
    ("دانشگاه علوم پزشکی تهران رتبه‌ی نخست را کسب کرد.", "hard", "long ezafe chain"),
    ("رنگ آبی آسمان بسیار زیباست.", "medium", "noun-adj ezafe"),
    ("درِ اتاق باز بود.", "hard", "ezafe on monosyllable"),
    ("وزارت امور خارجه بیانیه‌ای صادر کرد.", "hard", "institutional ezafe chain"),
    ("برگ‌های درختان پاییزی زرد شده‌اند.", "medium", "plural + ezafe"),
    ("سازمان حفاظت محیط زیست گزارش داد.", "hard", "four-word ezafe chain"),
    ("پسرِ همسایه دانشجوی پزشکی است.", "medium", "possessive ezafe"),
    ("مرکز آموزش عالی فنی و حرفه‌ای افتتاح شد.", "hard", "coordination inside ezafe"),
    ("صدای زنگ در بلند شد.", "hard", "ambiguous ezafe scope"),
    ("کیفیت هوای شهرهای بزرگ نگران‌کننده است.", "hard", "nested ezafe"),
    ("نتیجه‌ی نهایی مسابقه اعلام شد.", "medium", "ye-ezafe"),
    ("رئیس هیئت مدیره‌ی شرکت سخنرانی کرد.", "hard", "hamza + ezafe"),
    ("آب دریای خزر شور است.", "medium", "geographic ezafe"),
    ("طعم شیرین عسل طبیعی بی‌نظیر است.", "hard", "ezafe chain + ZWNJ"),
    ("مسئولِ بخشِ فروش پاسخ داد.", "hard", "double explicit ezafe"),
    ("خیابان ولیعصر طولانی‌ترین خیابان خاورمیانه است.", "hard", "proper name + superlative"),
    ("کلاس زبان انگلیسی فردا برگزار می‌شود.", "medium", "ezafe + loanword"),
])

# --- 7. half-space and compound words (20) ----------------------------------
_add("halfspace", [
    (f"او می{ZWNJ}رود و باز می{ZWNJ}گردد.", "hard", "verbal prefix ZWNJ x2"),
    (f"این کتاب{ZWNJ}ها بسیار ارزشمند هستند.", "hard", "plural ZWNJ"),
    (f"دانش{ZWNJ}آموزان در کلاس نشسته{ZWNJ}اند.", "hard", "compound noun + perfect ZWNJ"),
    (f"نمی{ZWNJ}توانم این کار را انجام دهم.", "hard", "negative prefix ZWNJ"),
    (f"بی{ZWNJ}نظیر و کم{ZWNJ}نظیر دو واژه{ZWNJ}ی متفاوت{ZWNJ}اند.", "hard", "four ZWNJ"),
    (f"هم{ZWNJ}کاران ما در بخش{ZWNJ}های مختلف مشغول{ZWNJ}اند.", "hard", "prefix + plural ZWNJ"),
    (f"روزنامه{ZWNJ}نگاران در نشست خبری حاضر شدند.", "medium", "compound profession"),
    (f"پژوهش{ZWNJ}گران یافته{ZWNJ}های خود را منتشر کردند.", "hard", "agent + plural ZWNJ"),
    (f"آن{ZWNJ}ها به خانه{ZWNJ}ی خود بازگشتند.", "medium", "pronoun ZWNJ"),
    (f"سیب{ZWNJ}زمینی و گوجه{ZWNJ}فرنگی خریدم.", "hard", "compound food nouns"),
    ("کتابها بسیار ارزشمند هستند.", "medium", "same word WITHOUT ZWNJ -- variant control"),
    ("میرود و بازمیگردد.", "medium", "joined spelling -- variant control"),
    ("می رود و باز می گردد.", "medium", "spaced spelling -- variant control"),
    (f"تصمیم{ZWNJ}گیری در این باره دشوار است.", "hard", "verbal noun compound"),
    (f"خوش{ZWNJ}بختانه همه چیز به خوبی پیش رفت.", "medium", "adverb ZWNJ"),
    (f"این دستگاه قابل{ZWNJ}اعتماد و کم{ZWNJ}مصرف است.", "hard", "adjectival compounds"),
    (f"برنامه{ZWNJ}نویسان نرم{ZWNJ}افزار جدیدی ساختند.", "hard", "tech compounds"),
    (f"چند{ZWNJ}رسانه{ZWNJ}ای و چند{ZWNJ}منظوره است.", "hard", "triple ZWNJ"),
    (f"وی گفت{ZWNJ}وگو با خبرنگاران را پذیرفت.", "hard", "گفت‌وگو classic ZWNJ"),
    (f"دل{ZWNJ}نشین{ZWNJ}ترین آهنگ را شنیدیم.", "hard", "compound + superlative ZWNJ"),
])

# --- 8. numbers and decimals (20) -------------------------------------------
_add("numbers", [
    ("قیمت این کتاب ۱۲۵۰۰۰ تومان است.", "medium", "Persian digits, large number"),
    ("او ۳٫۵ کیلوگرم سیب خرید.", "hard", "Persian decimal separator ٫"),
    ("جمعیت این شهر حدود 2500000 نفر است.", "medium", "Latin digits, millions"),
    ("دمای هوا به منفی ۱۵ درجه رسید.", "medium", "negative number"),
    ("شماره تماس من ۰۹۱۲۳۴۵۶۷۸۹ است.", "hard", "phone number digit string"),
    ("او در آزمون نمره‌ی ۱۹٫۷۵ گرفت.", "hard", "decimal grade"),
    ("٤٥٦ نفر در این نظرسنجی شرکت کردند.", "hard", "Arabic-Indic digits"),
    ("این ساختمان ۲۳ طبقه دارد.", "easy", "small number"),
    ("مسافت تهران تا مشهد ۹۰۰ کیلومتر است.", "medium", "distance"),
    ("عدد پی تقریباً برابر ۳٫۱۴۱۵۹ است.", "hard", "long decimal"),
    ("یک سوم دانش‌آموزان غایب بودند.", "medium", "fraction in words"),
    ("او رتبه‌ی ۱۲۳ را در کنکور کسب کرد.", "medium", "ordinal-ish rank"),
    ("وزن بسته ۰٫۷۵ کیلوگرم است.", "hard", "decimal below one"),
    ("در سال ۱۴۰۲ این قانون تصویب شد.", "medium", "Jalali year"),
    ("تعداد شرکت‌کنندگان از ۱۰۰۰۰ نفر گذشت.", "medium", "ten thousand"),
    ("پلاک خودروی او ۴۵ ب ۲۷۸ ایران ۱۱ است.", "hard", "license plate mixed"),
    ("او ۲ برادر و ۳ خواهر دارد.", "easy", "small counts"),
    ("کد پستی این آدرس 1934567890 است.", "hard", "10-digit Latin string"),
    ("نیمی از ۸۰ می‌شود ۴۰.", "medium", "arithmetic statement"),
    ("این عدد بین ۱۰۰ و ۲۰۰ قرار دارد.", "easy", "range"),
])

# --- 9. dates and times (20) -------------------------------------------------
_add("dates_times", [
    ("جلسه ساعت ۱۴:۳۰ آغاز می‌شود.", "hard", "24h time with colon"),
    ("امروز ۱۵ فروردین ۱۴۰۳ است.", "medium", "Jalali date"),
    ("قرار ما برای ۲۵ دسامبر ۲۰۲۴ است.", "medium", "Gregorian date"),
    ("پرواز ساعت ۶:۴۵ صبح از تهران حرکت می‌کند.", "hard", "time + am"),
    ("او در تاریخ ۱۳۷۰/۰۵/۱۲ متولد شد.", "hard", "slash-separated date"),
    ("مهلت ثبت‌نام تا ۳۱ شهریور تمدید شد.", "medium", "deadline + month"),
    ("ساعت هشت و نیم شب به خانه رسیدم.", "medium", "time in words"),
    ("نمایشگاه از ۵ تا ۱۲ آبان برگزار می‌شود.", "medium", "date range"),
    ("ساعت ۲۳:۵۹ دقیقه بود.", "hard", "near-midnight"),
    ("در قرن بیست و یکم فناوری پیشرفت زیادی کرد.", "medium", "century in words"),
    ("روز دوشنبه ۷ اسفند تعطیل رسمی است.", "medium", "weekday + date"),
    ("ربع ساعت دیگر می‌رسم.", "medium", "quarter hour idiom"),
    ("از ساعت ۹ صبح تا ۵ بعدازظهر کار می‌کنم.", "hard", "working hours span"),
    ("سال ۲۰۲۴ میلادی برابر با ۱۴۰۳ شمسی است.", "hard", "dual calendar"),
    ("تولدش سوم مرداد است.", "easy", "ordinal day"),
    ("ساعت دوازده و ده دقیقه‌ی ظهر.", "medium", "noon time in words"),
    ("مراسم رأس ساعت ۱۸ آغاز خواهد شد.", "hard", "formal time"),
    ("دهه‌ی نود میلادی دوران مهمی بود.", "medium", "decade"),
    ("سه شنبه هفته‌ی آینده ملاقات داریم.", "medium", "relative weekday"),
    ("نیم ساعت پیش تماس گرفت.", "easy", "relative past time"),
])

# --- 10. currency, percentages, units (15) ----------------------------------
_add("currency_units", [
    ("نرخ تورم به ۴۰٪ رسید.", "hard", "Arabic percent sign ٪"),
    ("قیمت دلار ۵۸۰۰۰ تومان اعلام شد.", "medium", "currency toman"),
    ("این محصول ۲۵% تخفیف دارد.", "hard", "Latin percent sign"),
    ("وزن بار ۱۲ تن است.", "easy", "unit ton"),
    ("سرعت خودرو ۱۲۰ کیلومتر بر ساعت بود.", "medium", "compound unit"),
    ("او ۵۰۰ ریال پرداخت کرد.", "easy", "rial"),
    ("مساحت این زمین ۲۵۰ متر مربع است.", "medium", "square meter"),
    ("حجم مخزن ۱۵ لیتر است.", "easy", "liter"),
    ("رشد اقتصادی ۳٫۲ درصد بود.", "hard", "decimal percent in words"),
    ("قیمت طلا هر گرم ۳۲۰۰۰۰۰ ریال شد.", "hard", "large currency"),
    ("این بسته ۲۵۰ گرم است.", "easy", "gram"),
    ("ارتفاع کوه دماوند ۵۶۷۱ متر است.", "medium", "elevation + proper noun"),
    ("مبلغ قرارداد ۱۰۰ میلیون تومان تعیین شد.", "medium", "million toman"),
    ("بازده سرمایه‌گذاری ۱۸٫۵٪ بود.", "hard", "decimal + percent sign"),
    ("فاصله ۲ متر و ۳۰ سانتی‌متر است.", "hard", "compound measurement"),
])

# --- 11. Iranian person and location names (20) -----------------------------
_add("names_places", [
    ("محمدرضا شجریان از بزرگ‌ترین خوانندگان ایران بود.", "hard", "person name + ZWNJ"),
    ("فروغ فرخزاد شاعر نامدار معاصر است.", "medium", "female poet name"),
    ("سعدی و حافظ در شیراز آرمیده‌اند.", "medium", "classical poets + city"),
    ("دانشگاه صنعتی شریف در تهران واقع است.", "medium", "institution + city"),
    ("اصفهان به نصف جهان معروف است.", "medium", "city + epithet"),
    ("کوه دماوند بلندترین قله‌ی ایران است.", "medium", "mountain name"),
    ("خلیج فارس در جنوب ایران قرار دارد.", "easy", "geographic"),
    ("ابوعلی سینا پزشک و فیلسوف بزرگی بود.", "hard", "classical name"),
    ("میدان نقش جهان در اصفهان ثبت جهانی شده است.", "hard", "monument name"),
    ("رودخانه‌ی زاینده‌رود از اصفهان می‌گذرد.", "hard", "river + double ZWNJ"),
    ("تبریز مرکز استان آذربایجان شرقی است.", "medium", "city + province"),
    ("بندرعباس در ساحل خلیج فارس قرار دارد.", "medium", "port city"),
    ("نیما یوشیج پدر شعر نو فارسی است.", "medium", "poet name"),
    ("جزیره‌ی کیش مقصد گردشگری محبوبی است.", "medium", "island name"),
    ("استان خوزستان تولیدکننده‌ی نفت است.", "medium", "province"),
    ("پاسارگاد آرامگاه کوروش بزرگ است.", "hard", "historic site + name"),
    ("مشهد میزبان زائران بسیاری است.", "medium", "city"),
    ("علی دایی رکورددار گلزنی بود.", "medium", "athlete name"),
    ("کرمانشاه در غرب کشور واقع شده است.", "medium", "city"),
    ("دریاچه‌ی ارومیه در حال احیا است.", "hard", "lake + ezafe"),
])

# --- 12. Arabic-origin Persian words (15) -----------------------------------
_add("arabic_origin", [
    ("مسئولیت این کار بر عهده‌ی من است.", "hard", "hamza on ye"),
    ("تأثیر این تصمیم بسیار زیاد بود.", "hard", "hamza on alef"),
    ("او با تعجب به من نگاه کرد.", "medium", "Arabic loan"),
    ("مؤسسه‌ی خیریه کمک‌های مردمی را جمع کرد.", "hard", "hamza on waw"),
    ("اطلاعات لازم را جمع‌آوری کردیم.", "medium", "Arabic plural pattern"),
    ("قرآن کتاب مقدس مسلمانان است.", "medium", "religious term"),
    ("موضوع جلسه بسیار مهم بود.", "easy", "common loan"),
    ("انتظار می‌رود وضعیت بهبود یابد.", "medium", "Arabic verbal noun"),
    ("مصلحت در سکوت بود.", "hard", "less common loan"),
    ("حقیقت را به او گفتم.", "easy", "common abstract"),
    ("تحقیقات علمي در اين زمينه ادامه دارد.", "hard", "ARABIC ye/kaf forms -- confusable test"),
    ("مطالعه‌ی دقيق مدارك ضروری است.", "hard", "mixed Arabic ي and ك"),
    ("عدالت اساس جامعه است.", "medium", "ع initial"),
    ("اکثریت اعضا موافقت کردند.", "hard", "Arabic plural اعضا"),
    ("شرایط فعلی مناسب نیست.", "medium", "Arabic plural شرایط"),
])

# --- 13. English loanwords and code-switching (15) --------------------------
_add("loanwords_codeswitch", [
    ("لطفاً فایل را دانلود کنید.", "medium", "download loan"),
    ("این اپلیکیشن روی موبایل نصب می‌شود.", "medium", "app + mobile"),
    ("او یک ایمیل برای من فرستاد.", "easy", "email"),
    ("سرور شرکت دیشب داون شد.", "hard", "server + down, tech slang"),
    ("لینک را در چت ارسال کن.", "medium", "link + chat"),
    ("تیم مارکتینگ کمپین جدیدی راه‌اندازی کرد.", "hard", "marketing + campaign"),
    ("please send me the report فردا.", "hard", "true code-switch EN->FA"),
    ("این مدل از Machine Learning استفاده می‌کند.", "hard", "Latin-script technical term"),
    ("اینترنت خانه‌ی ما پرسرعت است.", "medium", "internet"),
    ("او در شرکت Google کار می‌کند.", "hard", "Latin brand name"),
    ("فایل PDF را پرینت بگیر.", "hard", "acronym + verb"),
    ("پسورد خود را ریست کنید.", "medium", "password + reset"),
    ("کیفیت ویدیو خیلی خوب بود.", "easy", "video"),
    ("لپ‌تاپ من باتری‌اش ضعیف است.", "hard", "laptop + battery + ZWNJ"),
    ("این وب‌سایت ریسپانسیو طراحی شده است.", "hard", "website + responsive"),
])

# --- 14. difficult phoneme combinations (20) --------------------------------
_add("difficult_phonemes", [
    ("غلغلک دادن کودک را خنداند.", "hard", "غ + ل cluster"),
    ("قوطی کنسرو را باز کرد.", "hard", "ق + و"),
    ("خرخر کردن او خواب مرا آشفت.", "hard", "خ repetition"),
    ("ژاله بر برگ‌های ژرف نشسته بود.", "hard", "ژ initial x2"),
    ("حجت‌الاسلام سخنرانی کرد.", "hard", "ح + ج + ZWNJ"),
    ("عقرب در شکاف سنگ پنهان شد.", "hard", "ع + ق"),
    ("طوطی سبز روی شاخه نشست.", "medium", "ط initial"),
    ("ثروتمندان مالیات می‌پردازند.", "hard", "ث initial"),
    ("ضحاک در اساطیر ایران آمده است.", "hard", "ض initial"),
    ("ظرف‌های کثیف را شستم.", "hard", "ظ initial"),
    ("صبح زود از خواب برخاستم.", "medium", "ص initial"),
    ("مستحضرید که وقت کم است.", "hard", "consonant cluster"),
    ("اشتیاق او مشهود بود.", "hard", "ش + ت cluster"),
    ("تخصص او در رشته‌ی فیزیک است.", "hard", "خ + ص"),
    ("قرقره‌ی نخ روی زمین افتاد.", "hard", "ق + ر repetition"),
    ("سرسختانه از حق خود دفاع کرد.", "hard", "س + ر + س cluster"),
    ("مشکلات اقتصادی گسترش یافت.", "medium", "multi-syllable"),
    ("خواهرم خواب بود.", "hard", "خوا silent waw x2"),
    ("خویشاوندان ما در خوزستان زندگی می‌کنند.", "hard", "خوی + خوز"),
    ("استخر شنا تعطیل است.", "hard", "س+ت+خ cluster"),
])

# --- 15. emotion and speaking-style prompts (20) ----------------------------
_add("emotion_style", [
    ("خیلی خوشحالم که تو را می‌بینم!", "medium", "joy"),
    ("متأسفم که این خبر را می‌شنوی.", "medium", "sadness + hamza"),
    ("از دست تو خیلی عصبانی هستم.", "medium", "anger"),
    ("نمی‌دانم چه بگویم، واقعاً شگفت‌زده شدم.", "hard", "surprise + ZWNJ"),
    ("آرام باش، همه چیز درست می‌شود.", "medium", "calming"),
    ("چقدر دلم برایت تنگ شده بود.", "medium", "longing"),
    ("با کمال احترام، با شما موافق نیستم.", "hard", "formal disagreement"),
    ("وای خدای من، باورنکردنی است!", "medium", "shock"),
    ("لطفاً کمی صبر کنید، الان می‌آیم.", "medium", "polite waiting"),
    ("خسته‌ام، دیگر نمی‌توانم ادامه دهم.", "hard", "fatigue + ZWNJ"),
    ("تبریک می‌گویم! موفقیت را سزاوار بودی.", "medium", "congratulation"),
    ("می‌ترسم اتفاق بدی بیفتد.", "medium", "fear"),
    ("به تو افتخار می‌کنم.", "easy", "pride"),
    ("این تصمیم کاملاً اشتباه بود.", "medium", "firm criticism"),
    ("هیس! صدایی نیاور.", "medium", "whisper instruction"),
    ("راستش را بخواهی، مطمئن نیستم.", "medium", "hesitation"),
    ("عالی بود! دوباره تکرار کن.", "easy", "enthusiasm"),
    ("دلم گرفته است، حوصله‌ی هیچ کاری ندارم.", "hard", "melancholy idiom"),
    ("با صدای بلند و شمرده صحبت کنید.", "medium", "instructional style"),
    ("زمزمه‌کنان از کنار ما گذشت.", "hard", "soft narrative + ZWNJ"),
])


def write_manifest(path: str = "data/challenge_manifest.csv") -> None:
    """Emit Dataset C. ``finglish_text`` is filled later by transliterate.py."""
    import csv
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from normalize_persian import normalize_strict

    rows = []
    for i, (cat, text, diff, note) in enumerate(CHALLENGE):
        rows.append({
            "sample_id": f"challenge_{i:04d}",
            "category": cat,
            "persian_text": text,
            "finglish_text": "",
            "normalized_persian_text": normalize_strict(text),
            "expected_language": "fa+en" if cat == "loanwords_codeswitch" else "fa",
            "difficulty": diff,
            "notes": note,
        })
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    import collections

    rows = write_manifest()
    counts = collections.Counter(r["category"] for r in rows)
    print(f"total sentences: {len(rows)}")
    for c, n in counts.most_common():
        print(f"  {c:26s} {n:3d}")
    print(f"difficulty: {collections.Counter(r['difficulty'] for r in rows)}")
