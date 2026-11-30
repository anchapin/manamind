package manamind.forge;

import forge.LobbyPlayer;
import forge.ai.*;
import forge.deck.Deck;
import forge.deck.io.DeckSerializer;
import forge.game.*;
import forge.game.card.Card;
import forge.game.card.CounterEnumType;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import forge.card.MagicColor;
import forge.model.FModel;
import forge.player.GamePlayerUtil;
import java.io.*;
import java.util.*;

/**
 * One seat is driven by an external process over line-delimited JSON.
 * Protocol lines on stdout start with "@@MM " (Forge also logs to stdout);
 * replies on stdin are one line each:
 *   priority: an option index, where index == options.length means pass
 *   attack:   space-separated indices of creatures to attack with (may be empty)
 *   block:    space-separated "blocker:attacker" index pairs (may be empty)
 *
 * With -Dmanamind.expert=true every decision also carries "expert": what
 * Forge's own AI would do in this seat (priority: option index, where
 * options.length is pass and -2 means its pick is not in the list;
 * attack: attacker indices; block: [blocker, attacker] pairs). Replying
 * "e" plays the AI's own choice, so the piped seat is Forge AI and the
 * stream is a labelled imitation dataset (#79).
 */
public class PipeBench {
    static final String TAG = "@@MM ";
    static PrintStream proto;
    static BufferedReader in;
    static long decisions = 0, fallbacks = 0, errors = 0;
    static final boolean EXPERT = Boolean.getBoolean("manamind.expert");
    static long followed = 0, unmatched = 0;

    static boolean isE(String r) { return EXPERT && r.equals("e"); }

    /** Index of the AI's pick in our option list, or -2 if it isn't there. */
    static int indexOf(List<SpellAbility> legal, SpellAbility s) {
        for (int i = 0; i < legal.size(); i++) if (legal.get(i) == s) return i;
        for (int i = 0; i < legal.size(); i++) {
            SpellAbility o = legal.get(i);
            if (o.getHostCard() == s.getHostCard() && o.toString().equals(s.toString())) return i;
        }
        return -2;
    }

    static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c < 0x20) b.append(' ');
            else b.append(c);
        }
        return b.append('"').toString();
    }

    static String names(List<Card> cs) {
        StringJoiner j = new StringJoiner(",", "[", "]");
        for (Card c : cs) j.add(q(c.getName()));
        return j.toString();
    }

    /** First few readable keywords, comma-joined (feat1 schema v4). */
    static String kws(Card c) {
        StringBuilder b = new StringBuilder();
        int n = 0;
        for (Object k : c.getKeywords()) {
            if (n >= 8) break;
            String s = String.valueOf(k);
            if (s.isEmpty() || s.length() > 40) continue;
            if (b.length() > 0) b.append(',');
            b.append(s);
            n++;
        }
        return b.toString();
    }

    /** Unspent mana in the pool, one int per color, WUBRGC order. */
    static String pool(Player me) {
        forge.game.mana.ManaPool p = me.getManaPool();
        return p.getAmountOfColor(MagicColor.WHITE) + ","
                + p.getAmountOfColor(MagicColor.BLUE) + ","
                + p.getAmountOfColor(MagicColor.BLACK) + ","
                + p.getAmountOfColor(MagicColor.RED) + ","
                + p.getAmountOfColor(MagicColor.GREEN) + ","
                + p.getAmountOfColor(MagicColor.COLORLESS);
    }

    /** Per-card combat assignment state (schema v5), read off the Combat
     *  object itself. Never calls Card.isAttacking/isBlocking, which NPE
     *  outside combat; the Combat lookups are band-membership checks that
     *  are false/empty for any card when combat is inactive. */
    static String card(Card c, Combat combat) {
        boolean atk = combat != null && combat.isAttacking(c);
        boolean blk = combat != null && combat.isBlocking(c);
        int blockcnt = atk ? combat.getBlockers(c).size() : 0;
        return "{\"name\":" + q(c.getName())
                + ",\"type\":" + q(String.valueOf(c.getType()))
                + ",\"cost\":" + q(String.valueOf(c.getManaCost()))
                + ",\"cmc\":" + c.getCMC()
                + ",\"creature\":" + c.isCreature()
                + ",\"land\":" + c.isLand()
                + ",\"power\":" + (c.isCreature() ? c.getNetPower() : 0)
                + ",\"toughness\":" + (c.isCreature() ? c.getNetToughness() : 0)
                + ",\"tapped\":" + c.isTapped()
                + ",\"sick\":" + c.isSick()
                + ",\"kw\":" + q(kws(c))
                + ",\"dmg\":" + c.getDamage()
                + ",\"p1p1\":" + c.getCounters(CounterEnumType.P1P1)
                + ",\"m1m1\":" + c.getCounters(CounterEnumType.M1M1)
                + ",\"atk\":" + atk
                + ",\"blk\":" + blk
                + ",\"blockcnt\":" + blockcnt + "}";
    }

    static String cards(List<Card> cs, Combat combat) {
        StringJoiner j = new StringJoiner(",", "[", "]");
        for (Card c : cs) j.add(card(c, combat));
        return j.toString();
    }

    static String view(Game g, Player me) { return view(g, me, g.getCombat()); }

    static String view(Game g, Player me, Combat combat) {
        Player opp = me.getSingleOpponent();
        return "\"turn\":" + g.getPhaseHandler().getTurn()
                + ",\"phase\":" + q(String.valueOf(g.getPhaseHandler().getPhase()))
                + ",\"active\":" + (g.getPhaseHandler().getPlayerTurn() == me)
                + ",\"life\":[" + me.getLife() + "," + opp.getLife() + "]"
                + ",\"mana\":[" + pool(me) + "]"
                + ",\"hand\":" + cards(new ArrayList<>(me.getCardsIn(ZoneType.Hand)), combat)
                + ",\"opp_hand_size\":" + opp.getCardsIn(ZoneType.Hand).size()
                + ",\"battlefield\":" + cards(new ArrayList<>(me.getCardsIn(ZoneType.Battlefield)), combat)
                + ",\"opp_battlefield\":" + cards(new ArrayList<>(opp.getCardsIn(ZoneType.Battlefield)), combat)
                + ",\"graveyard\":" + names(new ArrayList<>(me.getCardsIn(ZoneType.Graveyard)))
                + ",\"opp_graveyard\":" + names(new ArrayList<>(opp.getCardsIn(ZoneType.Graveyard)))
                + ",\"library\":[" + me.getCardsIn(ZoneType.Library).size() + ","
                + opp.getCardsIn(ZoneType.Library).size() + "]";
    }

    static String ask(String json) {
        proto.println(TAG + json);
        proto.flush();
        try {
            String line = in.readLine();
            if (line == null) throw new IllegalStateException("driver closed stdin");
            return line.trim();
        } catch (IOException e) { throw new UncheckedIOException(e); }
    }

    static class PipeController extends PlayerControllerAi {
        PipeController(Game g, Player p, LobbyPlayer lp) { super(g, p, lp); }

        @Override
        public List<SpellAbility> chooseSpellAbilityToPlay() {
            decisions++;
            Player me = getPlayer();
            List<SpellAbility> legal = new ArrayList<>();
            try {
                List<SpellAbility> all = ComputerUtilAbility.getSpellAbilities(
                        ComputerUtilAbility.getAvailableCards(getGame(), me), me);
                all = ComputerUtilAbility.getOriginalAndAltCostAbilities(all, me);
                for (SpellAbility sa : all) {
                    try {
                        if (sa.canPlay() && getAi().canPlaySa(sa) == AiPlayDecision.WillPlay) legal.add(sa);
                    } catch (RuntimeException e) { errors++; }
                }
            } catch (RuntimeException e) { errors++; }
            Combat combat = getGame().getCombat();
            StringJoiner opts = new StringJoiner(",", "[", "]");
            for (SpellAbility sa : legal)
                opts.add("{\"text\":" + q(sa.getHostCard().getName() + " | " + sa.toString())
                        + ",\"land\":" + sa.isLandAbility() + ",\"spell\":" + sa.isSpell()
                        + ",\"card\":" + card(sa.getHostCard(), combat) + "}");
            List<SpellAbility> aiPick = null;
            String ex = "";
            if (EXPERT) {
                int ek;
                try {
                    aiPick = super.chooseSpellAbilityToPlay();
                    ek = aiPick == null || aiPick.isEmpty() ? legal.size() : indexOf(legal, aiPick.get(0));
                } catch (RuntimeException e) { errors++; aiPick = null; ek = -2; }
                if (ek == -2) unmatched++;
                ex = ",\"expert\":" + ek;
            }
            String r = ask("{\"t\":\"priority\"," + view(getGame(), me) + ",\"options\":" + opts + ex + "}");
            if (isE(r)) {
                followed++;
                return aiPick == null || aiPick.isEmpty() ? null : aiPick;
            }
            int k;
            try { k = Integer.parseInt(r); } catch (NumberFormatException e) { k = legal.size(); }
            if (k < 0 || k >= legal.size()) return null;
            return Collections.singletonList(legal.get(k));
        }

        @Override
        public void declareAttackers(Player attacker, Combat combat) {
            decisions++;
            if (combat.getDefenders().isEmpty()) return;
            var def = combat.getDefenders().get(0);
            List<Card> can = new ArrayList<>();
            for (Card c : attacker.getCreaturesInPlay()) if (CombatUtil.canAttack(c, def)) can.add(c);
            if (can.isEmpty()) return;
            String ex = "";
            if (EXPERT) {
                try { super.declareAttackers(attacker, combat); } catch (RuntimeException e) { errors++; }
                StringJoiner ej = new StringJoiner(",", "[", "]");
                for (int i = 0; i < can.size(); i++) if (combat.isAttacking(can.get(i))) ej.add(String.valueOf(i));
                ex = ",\"expert\":" + ej;
            }
            String r = ask("{\"t\":\"attack\"," + view(getGame(), attacker, combat) + ",\"options\":" + cards(can, combat) + ex + "}");
            if (isE(r)) { followed++; return; }
            if (EXPERT) for (Card c : new ArrayList<>(combat.getAttackers())) combat.removeFromCombat(c);
            for (String tok : r.split("\\s+")) {
                if (tok.isEmpty()) continue;
                try {
                    int i = Integer.parseInt(tok);
                    if (i >= 0 && i < can.size()) combat.addAttacker(can.get(i), def);
                } catch (NumberFormatException e) { errors++; }
            }
            if (!CombatUtil.validateAttackers(combat)) {
                fallbacks++;
                for (Card c : new ArrayList<>(combat.getAttackers())) combat.removeFromCombat(c);
                super.declareAttackers(attacker, combat);
            }
        }

        @Override
        public void declareBlockers(Player defender, Combat combat) {
            decisions++;
            List<Card> attackers = new ArrayList<>(combat.getAttackers());
            List<Card> blockers = new ArrayList<>(defender.getCreaturesInPlay());
            if (attackers.isEmpty() || blockers.isEmpty()) return;
            String ex = "";
            if (EXPERT) {
                try { super.declareBlockers(defender, combat); } catch (RuntimeException e) { errors++; }
                StringJoiner ej = new StringJoiner(",", "[", "]");
                for (int b = 0; b < blockers.size(); b++)
                    for (int a = 0; a < attackers.size(); a++)
                        if (combat.getBlockers(attackers.get(a)).contains(blockers.get(b))) {
                            ej.add("[" + b + "," + a + "]");
                            break;
                        }
                ex = ",\"expert\":" + ej;
            }
            String r = ask("{\"t\":\"block\"," + view(getGame(), defender, combat) + ",\"attackers\":" + cards(attackers, combat)
                    + ",\"blockers\":" + cards(blockers, combat) + ex + "}");
            if (isE(r)) { followed++; return; }
            if (EXPERT) for (Card b : blockers) if (combat.isBlocking(b)) combat.removeFromCombat(b);
            List<Card> added = new ArrayList<>();
            for (String tok : r.split("\\s+")) {
                String[] p = tok.split(":");
                if (p.length != 2) continue;
                try {
                    int b = Integer.parseInt(p[0]), a = Integer.parseInt(p[1]);
                    if (b >= 0 && b < blockers.size() && a >= 0 && a < attackers.size()
                            && !added.contains(blockers.get(b))
                            && CombatUtil.canBlock(attackers.get(a), blockers.get(b), combat)) {
                        combat.addBlocker(attackers.get(a), blockers.get(b));
                        added.add(blockers.get(b));
                    }
                } catch (NumberFormatException e) { errors++; }
            }
            if (CombatUtil.validateBlocks(combat, defender) != null) {
                fallbacks++;
                for (Card b : added) combat.removeFromCombat(b);
                super.declareBlockers(defender, combat);
            }
        }
    }

    static class PipeLobby extends LobbyPlayerAi {
        PipeLobby(String name) { super(name, EnumSet.noneOf(AIOption.class)); }

        @Override
        public Player createIngamePlayer(Game game, int id) {
            Player p = new Player(getName(), game, id);
            p.setFirstController(new PipeController(game, p, this));
            return p;
        }
    }

    public static void main(String[] args) throws Exception {
        proto = new PrintStream(new FileOutputStream(FileDescriptor.out), false, "UTF-8");
        in = new BufferedReader(new InputStreamReader(System.in, "UTF-8"));
        int games = Integer.parseInt(args[0]);
        Deck a = DeckSerializer.fromFile(new File(args[1]));
        Deck b = DeckSerializer.fromFile(new File(args[2]));
        System.setProperty("java.awt.headless", "true");
        forge.gui.GuiBase.setInterface(new forge.GuiDesktop());
        FModel.initialize(null, null);
        proto.println(TAG + "{\"t\":\"ready\"}");
        proto.flush();
        for (int i = 0; i < games; i++) {
            boolean pipeFirst = (i % 2 == 0);
            Deck pd = (i / 2) % 2 == 0 ? a : b, ad = pd == a ? b : a;
            PipeLobby pl = new PipeLobby("Manamind");
            LobbyPlayer al = GamePlayerUtil.createAiPlayer("ForgeAI", 0);
            RegisteredPlayer r1 = new RegisteredPlayer(pd).setPlayer(pl);
            RegisteredPlayer r2 = new RegisteredPlayer(ad).setPlayer(al);
            List<RegisteredPlayer> ps = pipeFirst ? List.of(r1, r2) : List.of(r2, r1);
            GameRules rules = new GameRules(GameType.Constructed);
            rules.setGamesPerMatch(1);
            Match m = new Match(rules, new ArrayList<>(ps), "pipe" + i);
            long t0 = System.currentTimeMillis();
            String result;
            int turns = -1;
            try {
                Game g = m.createGame();
                g.setNoGUIUser();
                m.startGame(g);
                GameOutcome o = g.getOutcome();
                turns = o == null ? -1 : o.getLastTurnNumber();
                result = o == null || o.isDraw() ? "draw" : (o.getWinningLobbyPlayer() == pl ? "win" : "loss");
            } catch (Throwable e) {
                result = "crash";
                e.printStackTrace(System.err);
            }
            proto.println(TAG + "{\"t\":\"game_over\",\"game\":" + i + ",\"result\":" + q(result)
                    + ",\"turns\":" + turns + ",\"ms\":" + (System.currentTimeMillis() - t0)
                    + ",\"deck\":" + q(pd.getName()) + ",\"on_play\":" + pipeFirst + "}");
            proto.flush();
        }
        proto.println(TAG + "{\"t\":\"done\",\"decisions\":" + decisions + ",\"fallbacks\":" + fallbacks
                + ",\"errors\":" + errors + ",\"expert_followed\":" + followed
                + ",\"expert_unmatched\":" + unmatched + "}");
        proto.flush();
        System.exit(0);
    }
}
