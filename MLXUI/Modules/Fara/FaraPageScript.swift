/// The script Fara1.5's browser window runs in its own isolated world: pages can't see it, change it or call it.
///
/// `look` finds and describes what is at a place and remembers it. `click` acts only when the same thing is still there, so a page
/// can't swap what the person approved.
nonisolated enum FaraPageScript {
    static let library = #"""
    const F = globalThis.__fara ??= {};
    const INTERACTIVE = 'a[href],area[href],button,input,select,textarea,label,summary,[contenteditable],[onclick],[role=button],[role=link],'
        + '[role=tab],[role=checkbox],[role=radio],[role=switch],[role=menuitem],[role=option],[role=combobox],[role=textbox],[role=searchbox]';
    const PLAIN = ['button','submit','image','reset','checkbox','radio','file','range','color'];

    function up(e, selector) {
        while (e) {
            const found = e.closest?.(selector);
            if (found) return found;
            e = e.getRootNode()?.host;
        }
        return null;
    }
    function hit(x, y) {
        let px = x * innerWidth, py = y * innerHeight;
        let e = document.elementFromPoint(px, py);
        while (e) {
            const inner = e.shadowRoot?.elementFromPoint(px, py);
            if (inner && inner !== e) { e = inner; continue; }
            if (e.tagName === 'IFRAME' || e.tagName === 'FRAME') {
                let page = null;
                try { page = e.contentDocument; } catch {}
                if (!page) return {e, foreign: true, px, py};
                const box = e.getBoundingClientRect();
                px -= box.left + e.clientLeft; py -= box.top + e.clientTop;
                const below = page.elementFromPoint(px, py);
                if (!below) return {e, px, py};
                e = below; continue;
            }
            return {e, px, py};
        }
        return null;
    }
    function focused() {
        let e = document.activeElement;
        while (e) {
            if (e.shadowRoot?.activeElement) { e = e.shadowRoot.activeElement; continue; }
            if (e.tagName === 'IFRAME') {
                let page = null;
                try { page = e.contentDocument; } catch {}
                if (page?.activeElement) { e = page.activeElement; continue; }
            }
            break;
        }
        return e && e !== e.ownerDocument.body && e !== e.ownerDocument.documentElement ? e : null;
    }
    function nameOf(e) {
        const label = e.labels?.[0]?.innerText;
        const shown = PLAIN.includes(e.type) ? e.value : '';
        const text = e.getAttribute('aria-label') || label || shown || (e.tagName === 'SELECT' ? '' : e.innerText) || e.placeholder
            || e.getAttribute('title') || e.getAttribute('alt') || e.querySelector?.('img[alt]')?.alt || e.name || '';
        return String(text).replace(/\s+/g, ' ').trim().slice(0, 80);
    }
    function kindOf(e) {
        const tag = e.tagName, type = (e.type || '').toLowerCase(), role = e.getAttribute('role');
        if (tag === 'INPUT' || tag === 'TEXTAREA') {
            const fill = (e.getAttribute('autocomplete') || '').toLowerCase();
            if (type === 'password' || /(^|\s)(cc-|one-time-code|current-password|new-password)/.test(fill)) return 'secret';
            if (tag === 'INPUT' && PLAIN.includes(type)) return type === 'file' ? 'file' : 'other';
            return e.hasAttribute('onclick') ? 'other' : 'text';
        }
        if (tag === 'SELECT') return 'select';
        if (e.isContentEditable) return 'text';
        if (e.hasAttribute('onclick')) return 'other';
        if (tag === 'BUTTON' && type === 'submit' && e.form) return 'other';
        if (tag === 'SUMMARY' || role === 'tab' || e.hasAttribute('aria-expanded')) return 'reveal';
        if ((tag === 'A' || tag === 'AREA') && !role && /^[a-z]+:\/\//i.test(e.href) && !e.hasAttribute('download')) {
            const here = location.href.split('#')[0];
            if (e.getAttribute('href').startsWith('#') && e.getAttribute('href').length > 1) return 'reveal';
            return e.href.split('#')[0] === here ? 'other' : 'link';
        }
        return 'other';
    }
    function describe(e) {
        return {kind: kindOf(e), name: nameOf(e), link: typeof e.href === 'string' ? e.href : '',
                options: e.tagName === 'SELECT' ? Array.from(e.options).slice(0, 60).map(o => o.text.trim()) : []};
    }
    function look(x, y) {
        const found = hit(x, y);
        F.seen = null;
        if (!found) return {kind: 'nothing', name: '', link: '', options: []};
        F.place = {x, y};
        if (found.foreign) return {kind: 'foreign', name: '', link: '', options: []};
        let target = up(found.e, INTERACTIVE);
        if (target?.tagName === 'LABEL' && target.control) target = target.control;
        F.seen = {hit: found.e, target: target || found.e};
        if (!target) return {kind: 'other', name: nameOf(found.e), link: '', options: []};
        return describe(target);
    }
    function still(x, y) {
        const now = hit(x, y);
        if (!F.seen || !now || !F.seen.target.isConnected) return null;
        let target = up(now.e, INTERACTIVE);
        if (target?.tagName === 'LABEL' && target.control) target = target.control;
        return (target || now.e) === F.seen.target ? now : null;
    }
    function fire(e, type, now, extra) {
        const Kind = type.startsWith('pointer') ? PointerEvent : MouseEvent;
        return e.dispatchEvent(new Kind(type, {bubbles: true, cancelable: true, composed: true, view: null,
            clientX: now.px, clientY: now.py, ...extra}));
    }
    function click(x, y, count, button) {
        const now = still(x, y);
        if (!now) return 'changed';
        const e = now.e, target = F.seen.target;
        for (const type of ['pointerover', 'mouseover', 'pointermove', 'mousemove']) fire(e, type, now);
        if (button === 2) {
            fire(e, 'mousedown', now, {button: 2, buttons: 2}); fire(e, 'mouseup', now, {button: 2});
            fire(e, 'contextmenu', now, {button: 2});
            return 'done';
        }
        for (let n = 1; n <= count; n++) {
            fire(e, 'pointerdown', now, {buttons: 1, detail: n, pointerId: 1, isPrimary: true});
            fire(e, 'mousedown', now, {buttons: 1, detail: n});
            const box = up(e, 'input,select,textarea,button,a[href],[contenteditable],[tabindex]') || (target.focus && target);
            if (n === 1 && box) box.focus({preventScroll: true});
            fire(e, 'pointerup', now, {detail: n, pointerId: 1, isPrimary: true});
            fire(e, 'mouseup', now, {detail: n});
            if (typeof e.click === 'function') e.click(); else fire(e, 'click', now, {detail: n});
        }
        if (count === 2) fire(e, 'dblclick', now, {detail: 2});
        if (count > 1 && kindOf(target) === 'text') selectAll(target);
        return 'done';
    }
    function hover(x, y) {
        const now = hit(x, y);
        F.place = {x, y};
        if (now && !now.foreign) for (const type of ['pointerover', 'mouseover', 'pointermove', 'mousemove']) fire(now.e, type, now);
        return 'done';
    }
    function selectAll(e) {
        if (typeof e.select === 'function') { e.select(); return; }
        e.ownerDocument.getSelection().selectAllChildren(e);
    }
    function focus() {
        const e = focused();
        return e ? describe(e) : {kind: 'nothing', name: '', link: '', options: []};
    }
    function changed(e) {
        e.dispatchEvent(new Event('input', {bubbles: true}));
        e.dispatchEvent(new Event('change', {bubbles: true}));
    }
    function type(text) {
        const e = focused();
        if (!e) return 'nothing';
        const kind = kindOf(e);
        if (kind === 'secret') return 'secret';
        if (kind === 'select') {
            const wanted = text.trim().toLowerCase();
            const options = Array.from(e.options);
            const found = options.find(o => o.text.trim().toLowerCase() === wanted) || options.find(o => o.text.toLowerCase().includes(wanted));
            if (!found || !wanted) return 'nooption';
            e.value = found.value; changed(e);
            return 'done';
        }
        if (kind !== 'text') return 'nothing';
        const before = e.value;
        if (e.ownerDocument.execCommand('insertText', false, text) && (before === undefined || e.value !== before || !text)) return 'done';
        if (before === undefined) return 'nothing';
        e.value = text; changed(e);
        return e.value ? 'done' : 'nothing';
    }
    function key(name, mods) {
        const e = focused() || document.body, page = e.ownerDocument;
        const event = {key: name, bubbles: true, cancelable: true, composed: true, ...mods};
        const go = e.dispatchEvent(new KeyboardEvent('keydown', event));
        if (go) {
            const text = e !== document.body && kindOf(e) === 'text';
            if (name === 'Enter' && !mods.ctrlKey && !mods.metaKey) {
                if (e.tagName === 'TEXTAREA' || e.isContentEditable) page.execCommand('insertText', false, '\n');
                else if (e.tagName === 'INPUT' && !PLAIN.includes(e.type) && e.form) {
                    changed(e);
                    const button = e.form.querySelector('button:not([type]),[type=submit],[type=image]');
                    e.form.requestSubmit(button && button.form === e.form ? button : undefined);
                } else if (e !== document.body) e.click();
            } else if (name === ' ') {
                if (text) page.execCommand('insertText', false, ' '); else if (e !== document.body) e.click();
            } else if (name.toLowerCase() === 'a' && (mods.ctrlKey || mods.metaKey)) { if (text) selectAll(e); }
            else if (name === 'Backspace') { if (text) page.execCommand('delete'); }
            else if (name === 'Delete') { if (text) page.execCommand('forwardDelete'); }
            else if (name === 'Tab') {
                const all = Array.from(document.querySelectorAll('a[href],button,input,select,textarea,[tabindex],[contenteditable]'))
                    .filter(n => n.tabIndex >= 0 && !n.disabled && n.offsetParent);
                const next = all[all.indexOf(e) + (mods.shiftKey ? -1 : 1)];
                if (next) next.focus();
            }
            else if (!text && name === 'PageDown') scroll(0, 0.9);
            else if (!text && name === 'PageUp') scroll(0, -0.9);
            else if (!text && name === 'End') scrollTo({top: document.documentElement.scrollHeight, behavior: 'instant'});
            else if (!text && name === 'Home') scrollTo({top: 0, behavior: 'instant'});
        }
        e.dispatchEvent(new KeyboardEvent('keyup', event));
        return 'done';
    }
    function scroll(right, down) {
        const start = F.place ? hit(F.place.x, F.place.y) : hit(0.5, 0.5);
        const dx = right * innerWidth, dy = down * innerHeight;
        let e = start && !start.foreign ? start.e : null;
        while (e && e !== e.ownerDocument.body && e !== e.ownerDocument.documentElement) {
            const style = getComputedStyle(e);
            const tall = dy && /(auto|scroll)/.test(style.overflowY)
                && (dy > 0 ? e.scrollTop + e.clientHeight < e.scrollHeight - 1 : e.scrollTop > 0);
            const wide = dx && /(auto|scroll)/.test(style.overflowX)
                && (dx > 0 ? e.scrollLeft + e.clientWidth < e.scrollWidth - 1 : e.scrollLeft > 0);
            if (tall || wide) { e.scrollBy({left: dx, top: dy, behavior: 'instant'}); return 'done'; }
            e = e.parentElement || e.getRootNode()?.host;
        }
        window.scrollBy({left: dx, top: dy, behavior: 'instant'});
        return 'done';
    }
    function pageText(limit) { return (document.body?.innerText || '').slice(0, limit); }

    """#
}
