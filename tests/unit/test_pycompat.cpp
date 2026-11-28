#include "core/PyCompat.h"

#include <QTest>

#include <cmath>

using namespace autotuner;

class PyCompatTest : public QObject {
    Q_OBJECT
private slots:
    void utf8ReplaceLikePython()
    {
        // Expected values printed by CPython 3.13: bytes.decode("utf-8", "replace").
        const auto decode = [](const QByteArray &b) { return py::decodeUtf8Replace(b).toUcs4(); };
        const uint r = 0xFFFD;
        QCOMPARE(decode("\xe2\x82"), (QList<uint>{r}));
        QCOMPARE(decode("\xf0\x80"), (QList<uint>{r, r}));
        QCOMPARE(decode("\xed\xa0\x80"), (QList<uint>{r, r, r}));
        QCOMPARE(decode("\xc0\xaf"), (QList<uint>{r, r}));
        QCOMPARE(decode("\xf4\x90\x80\x80"), (QList<uint>{r, r, r, r}));
        QCOMPARE(decode("a\xf0\x9f\x98" "b"), (QList<uint>{uint('a'), r, uint('b')}));
        QCOMPARE(decode("\xe0\xa0\x80"), (QList<uint>{0x800}));
        QCOMPARE(decode("\xf0\x9f\x98\x80!"), (QList<uint>{0x1F600, uint('!')}));
        QCOMPARE(decode("\xff"), (QList<uint>{r}));
        QCOMPARE(decode(QByteArray()), QList<uint>{});
    }

    void intCoercion()
    {
        QCOMPARE(py::toInt(Json(true)).value(), 1LL);
        QCOMPARE(py::toInt(Json(42)).value(), 42LL);
        QCOMPARE(py::toInt(Json(3.9)).value(), 3LL);
        QCOMPARE(py::toInt(Json(-3.9)).value(), -3LL);
        QCOMPARE(py::toInt(Json(" 12 ")).value(), 12LL);
        QCOMPARE(py::toInt(Json("1_000")).value(), 1000LL);
        QVERIFY(!py::toInt(Json("1.5")));
        QVERIFY(!py::toInt(Json("_1")));
        QVERIFY(!py::toInt(Json("1__0")));
        QVERIFY(!py::toInt(Json(nullptr)));
        QVERIFY(!py::toInt(Json::array()));
    }

    void floatCoercion()
    {
        QCOMPARE(py::toFloat(Json("0.5")).value(), 0.5);
        QCOMPARE(py::toFloat(Json(" +2 ")).value(), 2.0);
        QVERIFY(std::isinf(py::toFloat(Json("-inf")).value()));
        QVERIFY(!py::toFloat(Json("abc")));
    }

    void truthiness()
    {
        QVERIFY(!py::truthy(Json(nullptr)));
        QVERIFY(!py::truthy(Json(0)));
        QVERIFY(!py::truthy(Json("")));
        QVERIFY(!py::truthy(Json::array()));
        QVERIFY(py::truthy(Json("x")));
        QVERIFY(py::truthy(Json::array({1})));
    }

    void floatRepr()
    {
        // Expected values produced by CPython repr().
        const std::pair<double, const char *> cases[] = {
            {0.0, "0.0"}, {-0.0, "-0.0"}, {1.0, "1.0"}, {0.1, "0.1"}, {0.0001, "0.0001"}, {1e-05, "1e-05"},
            {0.00012345, "0.00012345"}, {123456789012345.6, "123456789012345.6"},
            {1000000000000000.0, "1000000000000000.0"}, {1e+16, "1e+16"}, {1.5e+16, "1.5e+16"}, {1e+22, "1e+22"},
            {2.5e-07, "2.5e-07"}, {5e-324, "5e-324"}, {1.7976931348623157e+308, "1.7976931348623157e+308"},
            {100.0, "100.0"}, {0.75, "0.75"}, {-3.25, "-3.25"}, {1234.5, "1234.5"}, {-1e-05, "-1e-05"},
            {9999999999999998.0, "9999999999999998.0"}, {0.001, "0.001"}};
        for (const auto &[v, want] : cases)
            QCOMPARE(QString::fromStdString(py::repr(v)), QString::fromLatin1(want));
    }

    void strRepr()
    {
        QCOMPARE(py::str(Json(1.0)), std::string("1.0"));
        QCOMPARE(py::str(Json(0.95)), std::string("0.95"));
        QCOMPARE(py::str(Json(true)), std::string("True"));
        QCOMPARE(py::str(Json(nullptr)), std::string("None"));
        QCOMPARE(py::strOrEmpty(Json(nullptr)), std::string());
    }
};

QTEST_GUILESS_MAIN(PyCompatTest)
#include "test_pycompat.moc"
