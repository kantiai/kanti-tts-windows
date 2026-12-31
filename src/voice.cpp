// Kanti Tiny as a Windows voice (SAPI 5). One COM class, no ATL.
#include <windows.h>
#include <sapi.h>
#include <sapiddk.h>
#include <sperror.h>
#include <math.h>
#include <new>
#include <string>
#include <vector>

extern "C" {
#include "kanti.h"
#include "sonic.h"
}

// {6B0E5C0B-6C0C-4F0E-9C53-4B414E544901}
static const CLSID CLSID_Kanti = {0x6b0e5c0b, 0x6c0c, 0x4f0e, {0x9c, 0x53, 0x4b, 0x41, 0x4e, 0x54, 0x49, 0x01}};
static const wchar_t CLSID_TEXT[] = L"{6B0E5C0B-6C0C-4F0E-9C53-4B414E544901}";
static const wchar_t TOKEN[] = L"SOFTWARE\\Microsoft\\Speech\\Voices\\Tokens\\KantiTiny";
static const size_t CHUNK = 60;  // Longer text is made sentence by sentence, so it starts at once and stops at once.

static HMODULE g_module;
static long g_objects;

static std::string utf8(const std::wstring &w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)(n > 0 ? n : 0), 0);
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static bool has_word(const std::wstring &s) {
    for (wchar_t c : s) if (iswalnum(c)) return true;
    return false;
}

// The voice is silent for most single marks, and reads "a" as the article.
static std::wstring spelled(const std::wstring &text) {
    static const struct { wchar_t c; const wchar_t *name; } names[] = {
        {L' ', L"space"}, {L'!', L"exclamation mark"}, {L'"', L"quote"}, {L'#', L"number sign"}, {L'$', L"dollar"},
        {L'%', L"percent"}, {L'&', L"ampersand"}, {L'\'', L"apostrophe"}, {L'(', L"left paren"}, {L')', L"right paren"},
        {L'*', L"star"}, {L'+', L"plus"}, {L',', L"comma"}, {L'-', L"dash"}, {L'.', L"dot"}, {L'/', L"slash"},
        {L':', L"colon"}, {L';', L"semicolon"}, {L'<', L"less than"}, {L'=', L"equals"}, {L'>', L"greater than"},
        {L'?', L"question mark"}, {L'@', L"at sign"}, {L'[', L"left bracket"}, {L'\\', L"backslash"}, {L']', L"right bracket"},
        {L'^', L"caret"}, {L'_', L"underscore"}, {L'`', L"back tick"}, {L'{', L"left brace"}, {L'|', L"vertical bar"},
        {L'}', L"right brace"}, {L'~', L"tilde"}};
    std::wstring out;
    for (wchar_t c : text) {
        const wchar_t *name = nullptr;
        for (auto &n : names) if (n.c == c) name = n.name;
        if (name && c == L' ' && text.size() > 1) continue;
        if (!out.empty()) out += L", ";
        if (name) out += name; else out += (wchar_t)towupper(c);
    }
    return out;
}

class Voice : public ISpTTSEngine, public ISpObjectWithToken {
    long refs_ = 1;
    ISpObjectToken *token_ = nullptr;

    struct Out {
        ISpTTSEngineSite *site;
        ULONGLONG bytes = 0;  // Written so far in this Speak call.
        bool stop = false;
    };

    static bool write(Out &out, const int16_t *pcm, size_t n) {
        // 40 ms at a time, so that a Stop is quick.
        while (n && !out.stop) {
            if (out.site->GetActions() & SPVES_ABORT) { out.stop = true; break; }
            ULONG part = (ULONG)(n < 960 ? n : 960), done = 0;
            HRESULT hr = out.site->Write(pcm, part * 2, &done);
            if (FAILED(hr)) { out.stop = true; break; }
            out.bytes += part * 2;
            pcm += part;
            n -= part;
        }
        return !out.stop;
    }

    static void event(Out &out, SPEVENTENUM id, SPEVENTLPARAMTYPE type, ULONGLONG at, WPARAM w, LPARAM l) {
        SPEVENT e = {};
        e.eEventId = id;
        e.elParamType = type;
        e.ullAudioStreamOffset = at;
        e.wParam = w;
        e.lParam = l;
        out.site->AddEvents(&e, 1);
    }

    static int collect(const int16_t *pcm, size_t n, void *user) {
        auto *v = (std::vector<int16_t> *)user;
        v->insert(v->end(), pcm, pcm + n);
        return 0;
    }

    // Speaks one piece. SOURCE is where its text starts in what the program gave us. PLAIN: text and source are the same.
    static void piece(Out &out, const std::wstring &text, ULONG source, bool plain, double speed, double pitch, double volume) {
        if (!has_word(text)) return;
        std::vector<int16_t> pcm;
        if (kanti_stream(utf8(text).c_str(), 0, collect, &pcm) < 0 || pcm.empty()) return;
        if (speed != 1.0 || pitch != 1.0) {
            sonicStream s = sonicCreateStream(KANTI_SAMPLE_RATE, 1);
            if (s) {
                sonicSetSpeed(s, (float)speed);
                sonicSetPitch(s, (float)pitch);
                sonicWriteShortToStream(s, pcm.data(), (int)pcm.size());
                sonicFlushStream(s);
                pcm.resize((size_t)sonicSamplesAvailable(s));
                if (!pcm.empty()) sonicReadShortFromStream(s, pcm.data(), (int)pcm.size());
                sonicDestroyStream(s);
            }
        }
        if (volume < 1.0) for (auto &x : pcm) x = (int16_t)(x * volume);
        size_t done = 0;
        ULONGLONG want = 0;
        out.site->GetEventInterest(&want);
        if (plain && !pcm.empty()) {
            // The voice gives no word times. A word starts where its share of the letters starts.
            if (want & SPFEI(SPEI_SENTENCE_BOUNDARY)) event(out, SPEI_SENTENCE_BOUNDARY, SPET_LPARAM_IS_UNDEFINED, out.bytes, text.size(), source);
            // Each word goes out when the sound has come to it: .NET programs take the time from the sound so far.
            if (want & SPFEI(SPEI_WORD_BOUNDARY)) {
                for (size_t i = 0; i < text.size();) {
                    if (iswspace(text[i])) { i++; continue; }
                    size_t j = i;
                    while (j < text.size() && !iswspace(text[j])) j++;
                    size_t at = (size_t)((double)pcm.size() * i / text.size());
                    if (!write(out, pcm.data() + done, at - done)) return;
                    done = at;
                    event(out, SPEI_WORD_BOUNDARY, SPET_LPARAM_IS_UNDEFINED, out.bytes, j - i, source + i);
                    i = j;
                }
            }
        }
        write(out, pcm.data() + done, pcm.size() - done);
    }

public:
    Voice() { InterlockedIncrement(&g_objects); }
    virtual ~Voice() { if (token_) token_->Release(); InterlockedDecrement(&g_objects); }

    STDMETHODIMP QueryInterface(REFIID id, void **p) override {
        if (!p) return E_POINTER;
        if (id == __uuidof(ISpTTSEngine) || id == IID_IUnknown) *p = static_cast<ISpTTSEngine *>(this);
        else if (id == __uuidof(ISpObjectWithToken)) *p = static_cast<ISpObjectWithToken *>(this);
        else { *p = nullptr; return E_NOINTERFACE; }
        AddRef();
        return S_OK;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return InterlockedIncrement(&refs_); }
    STDMETHODIMP_(ULONG) Release() override { long n = InterlockedDecrement(&refs_); if (!n) delete this; return n; }

    STDMETHODIMP SetObjectToken(ISpObjectToken *t) override {
        if (!t) return E_INVALIDARG;
        if (token_) return SPERR_ALREADY_INITIALIZED;
        token_ = t;
        t->AddRef();
        return S_OK;
    }
    STDMETHODIMP GetObjectToken(ISpObjectToken **t) override {
        if (!t) return E_POINTER;
        *t = token_;
        if (token_) token_->AddRef();
        return token_ ? S_OK : S_FALSE;
    }

    STDMETHODIMP GetOutputFormat(const GUID *, const WAVEFORMATEX *, GUID *id, WAVEFORMATEX **format) override {
        if (!id || !format) return E_POINTER;
        auto *f = (WAVEFORMATEX *)CoTaskMemAlloc(sizeof(WAVEFORMATEX));
        if (!f) return E_OUTOFMEMORY;
        *f = {WAVE_FORMAT_PCM, 1, KANTI_SAMPLE_RATE, KANTI_SAMPLE_RATE * 2, 2, 16, 0};
        *id = SPDFID_WaveFormatEx;
        *format = f;
        return S_OK;
    }

    STDMETHODIMP Speak(DWORD, REFGUID, const WAVEFORMATEX *, const SPVTEXTFRAG *frag, ISpTTSEngineSite *site) override {
        if (!frag || !site) return E_INVALIDARG;
        try {
            Out out{site};
            for (; frag && !out.stop; frag = frag->pNext) {
                DWORD actions = site->GetActions();
                if (actions & SPVES_ABORT) break;
                if (actions & SPVES_SKIP) {
                    // We read piece by piece and do not jump. Say so, so the program does not wait.
                    site->CompleteSkip(0);
                }
                long rate = 0;
                USHORT volume = 100;
                site->GetRate(&rate);
                site->GetVolume(&volume);
                rate += frag->State.RateAdj;
                double r = rate < -10 ? -10 : rate > 10 ? 10 : rate;
                double speed = r >= 0 ? pow(4.0, r / 10) : pow(2.0, r / 10);  // -10 is half, 10 is four times the speed.
                double semis = frag->State.PitchAdj.MiddleAdj;
                double pitch = pow(2.0, (semis < -10 ? -10 : semis > 10 ? 10 : semis) / 24.0);
                double loud = (volume > 100 ? 100 : volume) / 100.0 * (frag->State.Volume > 100 ? 100 : frag->State.Volume) / 100.0;
                std::wstring text(frag->pTextStart ? frag->pTextStart : L"", frag->pTextStart ? frag->ulTextLen : 0);

                switch (frag->State.eAction) {
                case SPVA_Silence: {
                    std::vector<int16_t> quiet((size_t)(frag->State.SilenceMSecs * (KANTI_SAMPLE_RATE / 1000)));
                    write(out, quiet.data(), quiet.size());
                    break;
                }
                case SPVA_Bookmark:
                    event(out, SPEI_TTS_BOOKMARK, SPET_LPARAM_IS_STRING, out.bytes, _wtol(text.c_str()), (LPARAM)text.c_str());
                    break;
                case SPVA_SpellOut:
                    piece(out, spelled(text), frag->ulTextSrcOffset, false, speed, pitch, loud);
                    break;
                case SPVA_Speak:
                case SPVA_Pronounce: {
                    std::wstring bare;
                    for (wchar_t c : text) if (!iswspace(c)) bare += c;
                    if (bare.size() == 1) { piece(out, spelled(bare), frag->ulTextSrcOffset, false, speed, pitch, loud); break; }
                    size_t start = 0;
                    while (start < text.size() && !out.stop) {
                        size_t end = text.size();
                        if (end - start > CHUNK) {
                            size_t good = 0;
                            for (size_t i = start + 1; i < end && (i < start + CHUNK || !good); i++) {
                                bool stop = iswspace(text[i]) && wcschr(L".!?:;\n", text[i - 1]);
                                if (stop && text[i - 1] == L'.') {  // Not after "Dr." or "p."
                                    size_t w = i - 1;
                                    while (w > start && iswalpha(text[w - 1])) w--;
                                    if (i - 1 - w < 4 && iswupper(text[w])) stop = false;
                                }
                                if (stop || (i > start + CHUNK * 2 && iswspace(text[i]))) good = i;
                            }
                            if (good) end = good;
                        }
                        size_t a = start, b = end;
                        while (a < b && iswspace(text[a])) a++;
                        while (b > a && iswspace(text[b - 1])) b--;
                        site->GetRate(&rate);
                        piece(out, text.substr(a, b - a), frag->ulTextSrcOffset + (ULONG)a, true, speed, pitch, loud);
                        start = end;
                    }
                    break;
                }
                default:
                    break;
                }
            }
        } catch (const std::bad_alloc &) {
            return E_OUTOFMEMORY;
        }
        return S_OK;
    }
};

struct Factory : IClassFactory {
    STDMETHODIMP QueryInterface(REFIID id, void **p) override {
        if (id != IID_IUnknown && id != IID_IClassFactory) { *p = nullptr; return E_NOINTERFACE; }
        *p = this;
        return S_OK;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return 2; }
    STDMETHODIMP_(ULONG) Release() override { return 1; }
    STDMETHODIMP CreateInstance(IUnknown *outer, REFIID id, void **p) override {
        if (outer) return CLASS_E_NOAGGREGATION;
        auto *v = new (std::nothrow) Voice;
        if (!v) return E_OUTOFMEMORY;
        HRESULT hr = v->QueryInterface(id, p);
        v->Release();
        return hr;
    }
    STDMETHODIMP LockServer(BOOL lock) override { lock ? InterlockedIncrement(&g_objects) : InterlockedDecrement(&g_objects); return S_OK; }
};
static Factory g_factory;

BOOL APIENTRY DllMain(HMODULE m, DWORD why, void *) {
    if (why == DLL_PROCESS_ATTACH) { g_module = m; DisableThreadLibraryCalls(m); }
    return TRUE;
}
STDAPI DllCanUnloadNow() { return g_objects ? S_FALSE : S_OK; }
STDAPI DllGetClassObject(REFCLSID c, REFIID id, void **p) {
    if (c != CLSID_Kanti) return CLASS_E_CLASSNOTAVAILABLE;
    kanti_init();
    return g_factory.QueryInterface(id, p);
}

static LONG put(const std::wstring &key, const wchar_t *name, const std::wstring &value) {
    HKEY k;
    LONG e = RegCreateKeyExW(HKEY_LOCAL_MACHINE, key.c_str(), 0, nullptr, 0, KEY_WRITE, nullptr, &k, nullptr);
    if (e) return e;
    e = RegSetValueExW(k, name, 0, REG_SZ, (const BYTE *)value.c_str(), (DWORD)((value.size() + 1) * sizeof(wchar_t)));
    RegCloseKey(k);
    return e;
}
STDAPI DllUnregisterServer() {
    RegDeleteTreeW(HKEY_LOCAL_MACHINE, TOKEN);
    RegDeleteTreeW(HKEY_LOCAL_MACHINE, (std::wstring(L"SOFTWARE\\Classes\\CLSID\\") + CLSID_TEXT).c_str());
    return S_OK;
}
STDAPI DllRegisterServer() {
    wchar_t path[2048];
    DWORD n = GetModuleFileNameW(g_module, path, 2048);
    if (!n || n >= 2048) return E_FAIL;
    std::wstring c = std::wstring(L"SOFTWARE\\Classes\\CLSID\\") + CLSID_TEXT, t = TOKEN, a = t + L"\\Attributes";
    LONG e = put(c, nullptr, L"Kanti Tiny voice");
    if (!e) e = put(c + L"\\InprocServer32", nullptr, path);
    if (!e) e = put(c + L"\\InprocServer32", L"ThreadingModel", L"Both");
    if (!e) e = put(t, nullptr, L"Kanti Tiny - English (United States)");
    if (!e) e = put(t, L"409", L"Kanti Tiny - English (United States)");
    if (!e) e = put(t, L"CLSID", CLSID_TEXT);
    if (!e) e = put(a, L"Name", L"Kanti Tiny");
    if (!e) e = put(a, L"Vendor", L"Kanti AI");
    if (!e) e = put(a, L"Language", L"409");
    if (!e) e = put(a, L"Gender", L"Female");
    if (!e) e = put(a, L"Age", L"Adult");
    if (e) { DllUnregisterServer(); return HRESULT_FROM_WIN32(e); }
    return S_OK;
}
